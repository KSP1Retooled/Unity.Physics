using KSP.Retooled.Physics.Entities;
using KSP.Retooled.Physics.Reports;
using KSP.Retooled.Physics.Stepping;
using KSP.Retooled.Physics.Interop;
using System;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Physics.Systems;
using Unity.Physics.Store.World;
using Unity.Physics.Collision.Queries.Snapshot;
using Unity.Physics.Configuration;
using Unity.Physics.Stepping;
using Unity.Physics.Stepping.Recording;

namespace KSP.Retooled.Physics.Host
{
    /// <summary>
    /// Managed state and built Unity Physics world for one native world.
    /// Discard on detach and rebuild on the next step or query.
    /// </summary>
    internal sealed unsafe class WorldState : IDisposable
    {
        private readonly StoreStepper* state;
        private readonly QueryWorld* query;
        private readonly WorldData* store;
        private FlightRecorder recorder;
        private bool recorderInputFailed;
        private bool recorderOutputFailed;

        internal WorldState(WorldData* store)
        {
            this.store = store;
            EnvironmentSwitches.ApplyToWorld();
            query = (QueryWorld*)UnsafeUtility.MallocTracked(sizeof(QueryWorld), UnsafeUtility.AlignOf<QueryWorld>(), Allocator.Persistent, 0);
            state = (StoreStepper*)UnsafeUtility.MallocTracked(sizeof(StoreStepper), UnsafeUtility.AlignOf<StoreStepper>(), Allocator.Persistent, 0);
            *state = new StoreStepper(store, NativeLibrary.RetooledPhysics_Globals(), query);
            TouchingHandOff.Restore(store, state->Touching);
        }

        /// <summary>Keeps the touching pairs for the next state of this world, before a detach discards this one.</summary>
        internal void SaveTouching()
        {
            TouchingHandOff.Save(store, state->Globals, state->Touching);
        }

        /// <summary>Waits for the refit of the dynamic tree that the last step left running, if there is one.</summary>
        internal void FinishPendingRefit()
        {
            state->FinishPendingRefit();
        }

        public void Dispose()
        {
            if (recorder != null)
            {
                FlightRecorder.Forget(recorder);
            }
            if (StepEntryPoints.Current == state)
            {
                StepEntryPoints.Current = null;
            }

            state->Dispose();
            UnsafeUtility.FreeTracked(state, Allocator.Persistent);
            UnsafeUtility.FreeTracked(query, Allocator.Persistent);
        }

        /// <summary>
        /// Run this world's physics systems when Entities has started. Before then, skip simulation.
        /// </summary>
        internal void Step(PhysicsSystemGroup group, float deltaTime, bool includeEntities)
        {
            // Refresh row pointers on every return path: Unity reads poses after this call, including skipped
            // or failed steps.
            try
            {
                if (group == null || deltaTime <= 0.0f)
                {
                    return;
                }

                // The last step's refit of the dynamic tree writes the built world, which this step builds again.
                state->FinishPendingRefit();
                state->IncludeEntityBodies = includeEntities;
                StepEntryPoints.Current = state;
                if (FlightRecorderSwitches.Enabled)
                {
                    StepAndRecord(group, deltaTime);
                }
                else
                {
                    group.Step(deltaTime);
                }
            }
            finally
            {
                BodyEntities.PrepareForJobs(store);
            }
        }

        private void StepAndRecord(PhysicsSystemGroup group, float deltaTime)
        {
            RecordedStep step = null;
            try
            {
                BodyEntities.PrepareForJobs(store);
                state->BeginRecorderStep();
                recorder = FlightRecorder.Start(recorder);
                step = recorder.Begin(state, deltaTime);
                recorderInputFailed = false;
            }
            catch (Exception error)
            {
                if (!recorderInputFailed)
                {
                    UnityEngine.Debug.LogWarning($"[FlightRecorder] Could not capture step input: {error}");
                    recorderInputFailed = true;
                }
            }

            try
            {
                group.Step(deltaTime);
                if (step != null)
                {
                    try
                    {
                        recorder.End(state, step);
                        recorderOutputFailed = false;
                    }
                    catch (Exception error)
                    {
                        if (!recorderOutputFailed)
                        {
                            UnityEngine.Debug.LogWarning($"[FlightRecorder] Could not capture step output: {error}");
                            recorderOutputFailed = true;
                        }
                    }
                }
            }
            finally
            {
                state->StopRecorderStep();
            }
        }

        /// <summary>
        /// Update built query data without simulation. Main thread only; return a QueryWorld result.
        /// </summary>
        internal int BuildForQueries()
        {
            // Inside a job, finish refit work directly and defer other world changes until a build outside the
            // job.
            if (Unity.Jobs.LowLevel.Unsafe.JobsUtility.IsExecutingJob)
            {
                state->HelpPendingRefit();
                return state->OnlyRefitPending ? StoreConstants.QueryWorldBuilt : StoreConstants.QueryWorldDeferred;
            }

            // The ECS singleton still exposes the mixed world, so native queries get a world of their own.
            if (state->HasEntityBodies && store->queryWorld != null)
            {
                state->FinishPendingRefit();
                if (state->OnlyRefitPending)
                {
                    return StoreConstants.QueryWorldBuilt;
                }

                // The build replaces colliders that ECS queries in the mixed world may still read. Only a build with
                // safety checks can detect such a job, so finish the ones that Entities knows about.
                BodyEntities.CompleteWorldReaders();
                if (!state->CanBuildNativeQueries())
                {
                    return StoreConstants.QueryWorldDeferred;
                }

                StepEntryPoints.BuildNativeQueries(state);
                return StoreConstants.QueryWorldBuilt;
            }

            if (!state->CanWriteContainers())
            {
                state->HelpPendingRefit();
                return StoreConstants.QueryWorldDeferred;
            }

            StepEntryPoints.BuildForQueries(state);
            return StoreConstants.QueryWorldBuilt;
        }

        /// <summary>
        /// Leaves the queries a world that they can read after a step threw: no world, and no refit to wait for.
        /// </summary>
        internal void AfterFailedStep()
        {
            state->ReleaseTreeAfterThrow();
        }
    }
}
