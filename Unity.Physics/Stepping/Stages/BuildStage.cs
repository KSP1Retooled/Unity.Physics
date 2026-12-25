using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Physics.Dynamics.Joint.Grouping;
using Unity.Physics.Dynamics.Joint.Translation;
using Unity.Physics.Configuration;
using Unity.Physics.Dynamics.Vehicles;
using Unity.Physics.Stepping.State;
using Unity.Physics.Store.World;
using Unity.Physics.Collision.Queries.Snapshot;
using Unity.Profiling;

namespace Unity.Physics.Stepping.Stages
{
    /// <summary>
    /// Builds the world for simulation or queries and schedules joints, vessels, and wheel updates.
    /// </summary>
    internal static unsafe class BuildStage
    {
        private static readonly ProfilerMarker StepScheduleMarker = new ProfilerMarker(ProfilerCategory.Physics, "Physics.Step.ScheduleBuild");

        private static readonly ProfilerMarker BuildJointsMarker = new ProfilerMarker(ProfilerCategory.Physics, "Physics.Build.Joints");
        private static readonly ProfilerMarker BuildPartitionMarker = new ProfilerMarker(ProfilerCategory.Physics, "Physics.Build.Partition");
        private static readonly ProfilerMarker BuildResetMarker = new ProfilerMarker(ProfilerCategory.Physics, "Physics.Build.Reset");
        private static readonly ProfilerMarker BuildScheduleBodiesMarker = new ProfilerMarker(ProfilerCategory.Physics, "Physics.Build.ScheduleBodies");
        private static readonly ProfilerMarker BuildScheduleBroadphaseMarker = new ProfilerMarker(ProfilerCategory.Physics, "Physics.Build.ScheduleBroadphase");

        private const int ParallelBatchSize = 64;

        // Building a joint costs much more than building a body, so each batch contains fewer joints.
        private const int JointBatchSize = 8;

        // Copying the joints for one unit requires copying a few hundred bytes.
        private const int CopyBatchSize = 64;

        private static JobHandle BuildBodies(WorldData* store, ref PhysicsWorld world, ref BodyPartition partition,
            ref StaticRows staticRows, ref TreeState trees, ref ColliderState colliders, ref bool builtWhole,
            float deltaTime, JobHandle dependency, in EntityPhysicsInput entities, out JobHandle bodiesBuilt)
        {
            using (BuildPartitionMarker.Auto())
            {
                bool hadEntityStatics = partition.entityStatics != 0;
                partition.Rebuild(store, entities.DynamicCount, entities.StaticCount);
                partition.entityJoints = entities.JointCount;

                // Indices in the static tree are relative to the static bodies. Queries and pair finding add the number
                // of dynamic bodies, so only changes to static bodies require rebuilding this tree.
                staticRows.NoteBuild(store, ref builtWhole);
                trees.treeMatchesHeld = builtWhole;
                if (hadEntityStatics || entities.StaticCount != 0)
                {
                    staticRows.staticsChanged = true;
                    trees.treeMatchesHeld = false;
                }

                builtWhole = false;
            }

            // Compare cached bounds only when body storage and dynamic count are retained and the cache remains
            // valid.
            bool compareBodies = trees.CanCompareBounds(ref world, ref partition);
            int dynamicBefore = world.NumDynamicBodies;
            bool keepStaticRows = entities.IsEmpty && staticRows.KeepsStaticRows(ref world, ref partition);

            // Reset the world with no joints. The joint build job fills them later.
            // Unity Physics schedules jobs that read the joints through deferred arrays before it knows the count.
            bool keptBodies;
            bool checkMemory = StepCacheSwitches.MemoryChecks;
            using (BuildResetMarker.Auto())
            {
                keptBodies = world.ResetAndKeepBodies(partition.StaticCount + 1, partition.DynamicCount,
                    entities.JointCount, checkMemory, out NativeArray<RigidBody> replaced);
                if (checkMemory)
                {
                    staticRows.QuarantineReplacedBodies(replaced, deltaTime > 0.0f);
                }
            }

            compareBodies &= keptBodies;
            keepStaticRows = staticRows.RetainOrRemember(ref world, ref partition, dynamicBefore, keepStaticRows, keptBodies);

            DynamicBoundsCache.View boundsView = trees.PrepareBounds(ref partition);

            // Pair creation and island finding depend on the bodies and trees, so schedule them first.
            // Joint compilation and vessel work can proceed alongside them.
            JobHandle broadphase;
            using (BuildScheduleBodiesMarker.Auto())
            {
                var bodiesJob = new StoreBodies.BuildBodiesJob
                {
                    Store = store->bodies,
                    DynamicIndices = partition.dynamicIndices.AsArray(),
                    StaticIndices = partition.staticIndices.AsArray(),
                    Bodies = world.Bodies,
                    MotionDatas = world.MotionDatas,
                    MotionVelocities = world.MotionVelocities,
                    DeltaTime = deltaTime,
                    Same = boundsView.Same,
                    CompareBodies = compareBodies,
                    KeepStatics = keepStaticRows,
                    EntityDynamics = entities.DynamicCount,
                    EntityStatics = entities.StaticCount,
                    IndexBodies = !entities.IsEmpty,
                    BodyIndex = world.CollisionWorld.EntityBodyIndexMap.AsParallelWriter(),
                };

                bodiesBuilt = bodiesJob.Schedule(bodiesJob.Count, ParallelBatchSize, dependency);
                if (!entities.IsEmpty)
                {
                    bodiesBuilt = entities.ScheduleBodies(ref world, partition.dynamicIndices.Length,
                        partition.staticIndices.Length, deltaTime, bodiesBuilt);
                }

                if (checkMemory)
                {
                    bodiesBuilt.Complete();
                    StaticRows.Validate(store, ref world, ref partition);
                }
                JobHandle.ScheduleBatchedJobs();
                broadphase = trees.ScheduleTrees(store, ref world, ref staticRows, ref partition, colliders.colliderWork, deltaTime, bodiesBuilt);
                JobHandle.ScheduleBatchedJobs();
            }

            return broadphase;
        }

        private static JobHandle BuildJoints(WorldData* store, ref PhysicsWorld world, ref BodyPartition partition,
            ref JointBuildState jointState, ref VesselState vessels, ref uint stepCount, float deltaTime,
            JobHandle dependency, in EntityPhysicsInput entities, JobHandle bodiesBuilt)
        {
            // Queries need no solver joints. During simulation, joint builds wait for collider jobs that write
            // body flags.
            JobHandle joints = dependency;
            if (deltaTime > 0.0f)
            {
                using var jointsSpan = BuildJointsMarker.Auto();

                // The group layout depends on topology. The joint build refreshes data that depends on other state.
                bool regrouped = jointState.FindGroups(store, dependency, out JobHandle groupsFound);

                bool compiledThisStep = vessels.CompileAndChoose(store, ref jointState, ref partition,
                    regrouped, ref stepCount, groupsFound);

                // The number of joints produced by each unit is not known in advance. JointTranslation.BuildJointsJob therefore writes a
                // separate stream range for each unit.
                JobHandle allocated = NativeStream.ScheduleConstruct(out NativeStream stream, jointState.jointUnits, groupsFound, Allocator.TempJob);
                JobHandle emitted = new JointTranslation.BuildJointsJob
                {
                    World = store,
                    States = jointState.jointStates->Ptr,
                    BuiltIndices = partition.builtIndices.AsArray(),
                    Units = jointState.jointUnits.AsDeferredJobArray(),
                    Output = stream.AsWriter(),
                    Written = jointState.jointsWritten.AsDeferredJobArray(),
                    Groups = jointState.jointGroups.AsDeferredJobArray(),
                    Members = jointState.jointGroupMembers.AsDeferredJobArray(),
                    DynamicCount = partition.DynamicCount,
                    AnchorIndex = world.NumBodies - 1,
                    DeltaTime = deltaTime,
                    Roles = jointState.jointRoles.AsDeferredJobArray(),
                    Locking = ForestSwitches.Locking,
                    LockFraction = ForestSwitches.LockFraction,
                    YieldFraction = ForestSwitches.YieldFraction,
                    Vessels = vessels.vesselSet.IsCreated,
                    UnitVessels = vessels.vesselBuild.UnitVessels.AsArray(),
                    VesselActive = vessels.vesselBuild.Active.AsArray(),
                }.Schedule(jointState.jointUnits, JointBatchSize, allocated);

                vessels.FillConstraints(store, ref jointState, compiledThisStep, groupsFound, emitted, dependency);

                JobHandle laidOut = new JointGrouping.LayOutJointsJob
                {
                    Written = jointState.jointsWritten,
                    Output = world.DynamicsWorld.InternalJointsList,
                    EntityJointCount = entities.JointCount,
                }.Schedule(emitted);

                JobHandle copied = new JointGrouping.CopyJointsJob
                {
                    Input = stream.AsReader(),
                    FirstJoints = jointState.jointsWritten.AsDeferredJobArray(),
                    Output = world.DynamicsWorld.InternalJointsList.AsDeferredJobArray(),
                }.Schedule(jointState.jointsWritten, CopyBatchSize, laidOut);

                joints = stream.Dispose(copied);
                if (entities.JointCount != 0)
                {
                    JobHandle entityJoints = entities.ScheduleJoints(ref world, laidOut, bodiesBuilt);
                    joints = JobHandle.CombineDependencies(joints, entityJoints);
                }
            }

            return joints;
        }

        /// <summary>
        /// Schedule wheel updates after the broadphase and before consumers of wheel-modified velocities and
        /// joints.
        /// Run only with wheels and a positive timestep.
        /// </summary>
        private static JobHandle ScheduleWheels(WorldData* store, StoreGlobals* globals, ref PhysicsWorld world,
            ref BodyPartition partition, float deltaTime, JobHandle broadphase, JobHandle joints,
            in ModelColliderFilters filters)
        {
            if (store->vehicleCount == 0 || deltaTime <= 0.0f)
            {
                return broadphase;
            }

            JobHandle wheels = new WheelSolver.WheelJob
            {
                Store = store,
                Globals = globals,
                Collision = world.CollisionWorld,
                MotionDatas = world.MotionDatas,
                MotionVelocities = world.MotionVelocities,
                BuiltIndices = partition.builtIndices.AsArray(),
                Joints = world.DynamicsWorld.InternalJointsList,
                AnchorIndex = world.NumBodies - 1,
                DeltaTime = deltaTime,
                ColliderFilters = filters,
            }.Schedule(JobHandle.CombineDependencies(broadphase, joints));
            world.DynamicsWorld.JointsBuilt = wheels;
            return wheels;
        }

        /// <summary>Builds the bodies, joints and broadphase for the simulation systems to advance.</summary>
        internal static JobHandle BuildWorld(WorldData* store, StoreGlobals* globals, ref PhysicsWorld world,
            ref BodyPartition partition, ref StaticRows staticRows, ref TreeState trees,
            ref JointBuildState jointState, ref VesselState vessels, ref ColliderState colliders,
            ref JobHandle forcesApplied, ref bool builtWhole, ref uint stepCount, float deltaTime, JobHandle dependency,
            in EntityPhysicsInput entities)
        {
            using var span = StepScheduleMarker.Auto();

            // Every job below waits for the forces, including the collider jobs, which write the flags that the forces
            // job reads.
            dependency = JobHandle.CombineDependencies(dependency, forcesApplied);
            JobHandle collidersReady = colliders.RefreshColliders(store, globals, trees.colliderChanges, dependency);
            // An interrupted step may leave vessel fill jobs running. Finish them before resizing vessel lists.
            vessels.vesselsFilled.Complete();
            JobHandle broadphase = BuildBodies(store, ref world, ref partition, ref staticRows, ref trees,
                ref colliders, ref builtWhole, deltaTime, collidersReady, in entities, out JobHandle bodiesBuilt);
            JobHandle joints = BuildJoints(store, ref world, ref partition, ref jointState, ref vessels,
                ref stepCount, deltaTime, collidersReady, in entities, bodiesBuilt);

            using (BuildScheduleBroadphaseMarker.Auto())
            {
                // Build joints alongside the broadphase. Only dispatch pair creation needs to wait for them.
                world.DynamicsWorld.JointsBuilt = joints;
                JobHandle ready = ScheduleWheels(store, globals, ref world, ref partition, deltaTime, broadphase, joints,
                    in entities.ColliderFilters);
                if (entities.HasWheels)
                {
                    ready = entities.WheelSolver.Schedule(world, store, globals->engineObjectIdOffset,
                        deltaTime, ready, in entities.ColliderFilters, globals);
                }

                return ready;
            }
        }

        /// <summary>
        /// Update built statics and their tree from store poses, recording the version to avoid redundant work.
        /// </summary>
        private static void PoseStatics(WorldData* store, ref PhysicsWorld world, ref BodyPartition partition,
            ref StaticRows staticRows, ref TreeState trees, ref ColliderState colliders)
        {
            staticRows.NotePoseUpdate(store);
            trees.treeMatchesHeld = true;
            JobHandle posed = new StoreBodies.PoseStaticsJob
            {
                Store = store->bodies,
                StaticIndices = partition.staticIndices.AsArray(),
                StaticBodies = world.StaticBodies,
            }.Schedule(partition.staticIndices.Length, ParallelBatchSize, default);

            world.CollisionWorld.ScheduleUpdateStaticTree(ref world, trees.BuildStaticTree(staticRows.staticsChanged), trees.ScheduleShiftStaticTree(store, ref world, staticRows.staticsChanged, colliders.colliderWork, posed), true).Complete();
        }

        /// <summary>Finish pending refit work and check whether queries need a new build.</summary>
        internal static bool BeginQueryBuild(WorldData* store, ref TreeState trees, ref QuerySnapshotState queries)
        {
            trees.FinishPendingRefit(store);

            return queries.BeginBuild(store);
        }

        /// <summary>Update the built world from prepared store rows without advancing time.</summary>
        internal static void BuildForQueries(WorldData* store, StoreGlobals* globals, QueryWorld* query,
            ref PhysicsWorld world, ref BodyPartition partition, ref StaticRows staticRows, ref TreeState trees,
            ref QuerySnapshotState queries, ref ColliderState colliders, ref JobHandle forcesApplied, ref JobHandle vesselsFilled)
        {
            // The last build is still valid except for the poses of static bodies. The query snapshot contains no data
            // that depends on a pose.
            if (partition.entityDynamics == 0 && partition.entityStatics == 0
                && queries.CanUpdateStaticPoses(store, globals, ref colliders))
            {
                PoseStatics(store, ref world, ref partition, ref staticRows, ref trees, ref colliders);
                queries.PublishQueryWorld(store, query, ref world);
                return;
            }

            // A step that threw between ApplyForces and BuildWorld can have left the forces job running, and the collider
            // jobs write the flags that it reads.
            forcesApplied.Complete();
            JobHandle collidersReady = colliders.RefreshColliders(store, globals, trees.colliderChanges, default);
            // The query build also waits for any vessel work left by the prior step.
            vesselsFilled.Complete();
            JobHandle broadphase = BuildBodies(store, ref world, ref partition, ref staticRows, ref trees,
                ref colliders, ref queries.builtWhole, 0.0f, collidersReady, default, out _);
            queries.ScheduleQuerySnapshot(store, globals, ref world, ref partition, broadphase).Complete();
            broadphase.Complete();
            trees.MarkBoundsCurrent();
            queries.FinishQuerySnapshot();
            queries.PublishQueryWorld(store, query, ref world);
        }

        /// <summary>
        /// Build a separate world of native bodies for queries, and leave the mixed world to the ECS singleton. The mixed
        /// world keeps the poses of the last step.
        /// </summary>
        internal static void BuildNativeQueries(WorldData* store, StoreGlobals* globals, QueryWorld* query,
            ref PhysicsWorld mixed, ref BodyPartition mixedPartition, ref NativeQueryWorldState native, ref TreeState trees,
            ref QuerySnapshotState queries, ref ColliderState colliders, ref JobHandle forcesApplied)
        {
            forcesApplied.Complete();
            colliders.RefreshColliders(store, globals, trees.colliderChanges, default).Complete();
            if (colliders.colliderWork.Length != 0)
            {
                // The next step decides whether to keep the mixed world's static tree from its own refresh, which won't
                // list the colliders that this one replaced. Make it build the tree again.
                queries.builtWhole = false;
            }

            new NativeQueryWorldState.RepointCollidersJob
            {
                Store = store->bodies,
                StoreCount = (int)store->bodyCount,
                Bodies = mixed.Bodies,
                NativeDynamics = mixedPartition.dynamicIndices.Length,
                NativeStatics = mixedPartition.staticIndices.Length,
                FirstStatic = mixed.NumDynamicBodies,
            }.Run();

            JobHandle built = native.ScheduleBuild(store);
            queries.ScheduleQuerySnapshot(store, globals, ref native.world, ref native.partition, built).Complete();
            built.Complete();
            native.FinishBuild();
            queries.FinishQuerySnapshot();
            queries.PublishNativeWorld(store, query, ref native.world);
        }
    }
}
