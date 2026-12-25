using KSP.Retooled.Physics.Entities;
using KSP.Retooled.Physics.Host;
using KSP.Retooled.Physics.Reports;
using KSP.Retooled.Physics.Interop;
using Unity.Burst;
using Unity.Entities;
using Unity.Jobs;
using Unity.Physics;
using Unity.Physics.Collision.World.Trees;
using Unity.Physics.Stepping;
using Unity.Physics.Stepping.State;
using Unity.Physics.Systems;
using Unity.Profiling;

namespace KSP.Retooled.Physics.Stepping
{
    /// <summary>
    /// Burst entry points for StoreStepper. Current selects the scene being stepped by the shared physics system
    /// group.
    /// </summary>
    [BurstCompile]
    internal static unsafe class StepEntryPoints
    {
        private static readonly ProfilerMarker StepWaitForSolveMarker = new ProfilerMarker(ProfilerCategory.Physics, "Physics.Step.WaitForSolve");

        private readonly struct CurrentKey { }

        internal struct EntityMotionExport
        {
            internal bool Enabled;
            internal EntityQuery Bodies;
            internal PhysicsWorldExporter.ExportDynamicBodiesJob Job;
            internal MixedContactCapture Contacts;
            internal EntityJointBreaks JointBreaks;
            internal EntityQueryWorldState* QueryWorld;
        }

        private static readonly SharedStatic<nint> CurrentState = SharedStatic<nint>.GetOrCreate<CurrentKey>();

        internal static StoreStepper* Current
        {
            get => (StoreStepper*)CurrentState.Data;
            set => CurrentState.Data = (nint)value;
        }

        [BurstCompile]
        internal static void ApplyForces(float deltaTime)
        {
            NoteRunInMono();
            StoreStepper* state = Current;
            state->BeginForces();
            BodyEntities.PrepareForJobs(state->Store);
            state->ApplyForces(deltaTime);
        }

        [BurstCompile]
        internal static void BuildWorld(float deltaTime, JobHandle* dependency)
        {
            *dependency = Current->BuildWorld(deltaTime, *dependency);
        }

        [BurstCompile]
        internal static void BuildWorld(float deltaTime, JobHandle* dependency, EntityPhysicsInput* entities)
        {
            *dependency = Current->BuildWorld(deltaTime, *dependency, in *entities);
        }

        [BurstCompile]
        internal static void SortIslands(SimulationSingleton* singleton, SimulationStepInput* input, JobHandle* dependency)
        {
            *dependency = Current->SortIslands(*singleton, ref *input, *dependency);
        }

        [BurstCompile]
        internal static void ReadContacts(SimulationSingleton* singleton, float deltaTime, JobHandle* dependency)
        {
            *dependency = Current->ReadContacts(*singleton, deltaTime, *dependency);
        }

        [BurstCompile]
        internal static void PrepareSolve(SimulationSingleton* singleton, SimulationStepInput* input, JobHandle* dependency)
        {
            *dependency = Current->PrepareSolve(*singleton, ref *input, *dependency);
        }

        [BurstCompile]
        internal static void FinishStep(Simulation* simulation, float deltaTime, JobHandle* systems,
            EntityMotionExport* export)
        {
            Current->preparedSimulation = null;
            FinishStep(Current, *simulation, deltaTime, *systems, in *export);
        }

        /// <summary>
        /// Finish a prepared step, possibly while solving is still running. Return one, or zero if no step is
        /// prepared.
        /// </summary>
        [BurstCompile]
        internal static int FinishPreparedStep(float deltaTime, JobHandle* systems)
        {
            EntityMotionExport export = default;
            return FinishPreparedStep(deltaTime, systems, &export);
        }

        [BurstCompile]
        internal static int FinishPreparedStep(float deltaTime, JobHandle* systems, EntityMotionExport* export)
        {
            Simulation* simulation = Current->preparedSimulation;
            if (simulation == null)
            {
                return 0;
            }

            Current->preparedSimulation = null;
            FinishStep(Current, *simulation, deltaTime, *systems, in *export);
            return 1;
        }

        [BurstCompile]
        internal static void BuildForQueries(StoreStepper* state)
        {
            NoteRunInMono();
            if (state->BeginQueryBuild())
            {
                BodyEntities.PrepareForJobs(state->Store);
                state->BuildForQueries();
            }
        }

        [BurstCompile]
        internal static void BuildNativeQueries(StoreStepper* state)
        {
            NoteRunInMono();
            BodyEntities.PrepareForJobs(state->Store);
            state->BuildNativeQueries();
        }

        private static void FinishStep(StoreStepper* state, Simulation simulation, float deltaTime, JobHandle systems,
            in EntityMotionExport export)
        {
            JobHandle pending = systems;
            bool finished = false;
            try
            {
                JobHandle contactsReady = state->ScheduleBeforeContacts(ref simulation, deltaTime, ref pending,
                    out JobHandle snapshot, out JobHandle sleep, out JobHandle writtenBack);
                if (export.QueryWorld != null)
                {
                    state->ScheduleEntityQueries(ref *export.QueryWorld, writtenBack, ref pending);
                }

                if (export.JointBreaks.Enabled)
                {
                    JobHandle inputs = JobHandle.CombineDependencies(pending, contactsReady);
                    export.JointBreaks.Schedule(simulation.ImpulseEvents.EventDataStream, deltaTime, inputs, ref pending);
                }

                if (export.Enabled)
                {
                    var job = export.Job;
                    PhysicsWorld world = state->World;
                    job.MotionDatas = world.MotionDatas;
                    job.MotionVelocities = world.MotionVelocities;
                    JobHandle exported = job.ScheduleParallel(export.Bodies,
                        JobHandle.CombineDependencies(systems, writtenBack));
                    pending = JobHandle.CombineDependencies(pending, exported);
                }

                JobHandle published = ContactReport.Schedule(state, contactsReady);
                pending = JobHandle.CombineDependencies(pending, published);
                JobHandle fallen = state->ScheduleSleep(published, snapshot, sleep);
                pending = JobHandle.CombineDependencies(pending, fallen);
                if (state->HasEntityBodies)
                {
                    // An entity owner can release its collider as soon as the step returns.
                    pending = JobHandle.CombineDependencies(pending, state->PendingRefit);
                }

                if (export.Contacts.Enabled)
                {
                    JobHandle captureInputs = systems;
                    if (state->HasEntityBodies)
                    {
                        captureInputs = JobHandle.CombineDependencies(captureInputs, writtenBack);
                        captureInputs = JobHandle.CombineDependencies(captureInputs, simulation.FinalSimulationJobHandle,
                            state->PendingRefit);
                    }

                    export.Contacts.Schedule(ref simulation, state->World, state->Store->bodies,
                        state->Globals->engineObjectIdOffset, state->HasEntityBodies,
                        captureInputs, ref pending);
                }

                {
                    using var scope = StepWaitForSolveMarker.Auto();
                    pending.Complete();
                }

                finished = true;
            }
            finally
            {
                if (!finished)
                {
                    pending.Complete();
                }
            }

            if (state->HasEntityBodies)
            {
                state->RetireRefit();
            }

            state->PublishQueries();
        }

        /// <summary>
        /// Help remaining dynamic refit work from a query on any thread; see SharedDynamicTreeRefit.Help.
        /// </summary>
        [BurstCompile(DisableSafetyChecks = true)]
        [AOT.MonoPInvokeCallback(typeof(ManagedCallbacks.RefitFunction))]
        internal static void HelpRefit(void* refit)
        {
            bool ranInMono = false;
            HelpRefitInMono(refit, ref ranInMono);
            if (!ranInMono)
            {
                ((SharedDynamicTreeRefit*)refit)->Help();
            }
        }

        /// <summary>Burst omits this method, so it runs only in Mono, which must not let an exception reach the plugin.</summary>
        [BurstDiscard]
        private static void HelpRefitInMono(void* refit, ref bool ranInMono)
        {
            ranInMono = true;
            try
            {
                ((SharedDynamicTreeRefit*)refit)->Help();
            }
            catch (System.Exception e)
            {
                UnityEngine.Debug.LogException(e);
            }
        }

        /// <summary>Burst omits this method, so it runs only in Mono.</summary>
        [BurstDiscard]
        private static void NoteRunInMono()
        {
            BackendCounters.NoteManagedStep();
        }
    }
}
