using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Physics.Dynamics.Contacts;
using Unity.Physics.Dynamics.Sleep;
using Unity.Physics.Stepping.State;
using Unity.Physics.Store.World;
using Unity.Profiling;

namespace Unity.Physics.Stepping.Stages
{
    /// <summary>
    /// Reads narrow-phase contacts, applies materials, and schedules manifold merge and wake work.
    /// </summary>
    internal static unsafe class ContactStage
    {
        private static readonly ProfilerMarker StepScheduleMarker = new ProfilerMarker(ProfilerCategory.Physics, "Physics.Step.ScheduleContacts");

        private const int ParallelBatchSize = 64;

        /// <summary>Reads the contacts produced by the narrow phase before the Jacobians are built from them.</summary>
        internal static JobHandle ReadContacts(WorldData* store, StoreGlobals* globals, ref PhysicsWorld world,
            ref BodyPartition partition, ref ContactState contactState, ref JobHandle warmStartsIndexed,
            SimulationSingleton singleton, float deltaTime, JobHandle dependency, in ModelColliderFilters filters)
        {
            using var span = StepScheduleMarker.Auto();

            // Submit the batched jobs so that workers can run them while the main thread schedules the jobs below.
            JobHandle.ScheduleBatchedJobs();

            contactState.ForgetRemovedImpulses(store);

            contactState.manifolds.Clear();
            contactState.manifoldPoints.Clear();
            JobHandle read = dependency;
            JobHandle merged = dependency;
            NativeArray<int> wakeRequests = default;
            int* requests = null;
            var motions = (MotionVelocity*)NativeArrayUnsafeUtility.GetUnsafeBufferPointerWithoutChecks(world.MotionVelocities);
            NativeStream contacts = singleton.AsSimulationPtr()->StepContext.Contacts;
            JobHandle jointWakes = dependency;
            if (partition.entityDynamics != 0 && partition.dynamicIndices.Length != 0
                && (contacts.IsCreated || partition.entityJoints != 0))
            {
                wakeRequests = new NativeArray<int>(partition.dynamicIndices.Length + 1, Allocator.TempJob);
                requests = (int*)wakeRequests.GetUnsafePtr();
                if (partition.entityJoints != 0)
                {
                    jointWakes = new WakePropagation.RequestEntityJointWakesJob
                    {
                        Joints = world.DynamicsWorld.InternalJointsList.GetUnsafeList(),
                        Bodies = store->bodies,
                        Motions = motions,
                        Requests = requests,
                        NativeDynamics = partition.dynamicIndices.AsArray(),
                        DynamicCount = world.NumDynamicBodies,
                        GravityStep = store->gravity * deltaTime,
                    }.Schedule(partition.entityJoints, ParallelBatchSize,
                        JobHandle.CombineDependencies(dependency, world.DynamicsWorld.JointsBuilt));
                }
            }

            if (contacts.IsCreated)
            {
                NativeStream.Reader reader = contacts.AsReader();
                read = new ContactBuckets.PrepareContactBucketsJob
                {
                    Contacts = reader,
                    Buckets = contactState.contactBuckets,
                    Filled = contactState.filledContactBuckets,
                }.Schedule(read);
                read = new ContactMaterials.ReadContactsJob
                {
                    Contacts = reader,
                    Buckets = contactState.contactBuckets,
                    Store = store->bodies,
                    Globals = globals,
                    ColliderFilters = filters,
                    Bodies = (RigidBody*)NativeArrayUnsafeUtility.GetUnsafeBufferPointerWithoutChecks(world.Bodies),
                    MixedWakes = requests,
                    Motions = motions,
                    NativeDynamics = partition.dynamicIndices.Length,
                    DynamicCount = world.NumDynamicBodies,
                    ContactTolerance = world.CollisionWorld.CollisionTolerance,
                    LastImpulses = contactState.lastImpulses,
                    DeltaTime = deltaTime,
                    GravityStep = store->gravity * deltaTime,
                    BounceThreshold = store->bounceThreshold,
                }.ScheduleUnsafe(contacts, 1, read);

                merged = ContactBuckets.ScheduleMerge(contactState.filledContactBuckets, contactState.contactBuckets,
                    contactState.mergeOffsets, contactState.manifolds, contactState.manifoldPoints, read);
            }

            // Only warm starting requires the merged manifolds before solving. Merging the manifolds can therefore run
            // in parallel with building the Jacobians.
            warmStartsIndexed = new WarmStart.IndexWarmStartsJob { Records = contactState.manifolds, WarmStarts = contactState.warmStarts }.Schedule(merged);

            if (wakeRequests.IsCreated)
            {
                read = new WakePropagation.ApplyMixedWakesJob
                {
                    Bodies = store->bodies,
                    Requests = requests,
                    Motions = motions,
                    DynamicIndices = partition.dynamicIndices.AsArray(),
                }.Schedule(partition.dynamicIndices.Length, ParallelBatchSize, JobHandle.CombineDependencies(read, jointWakes));
            }

            if (!contacts.IsCreated)
            {
                if (wakeRequests.IsCreated)
                    return wakeRequests.Dispose(read);

                return read;
            }

            JobHandle woken = new WakePropagation.WakeTouchedBodiesJob
            {
                World = store,
                Filled = contactState.filledContactBuckets,
                Buckets = contactState.contactBuckets,
                DynamicIndices = partition.dynamicIndices.AsArray(),
                Motions = motions,
                MixedWakes = requests,
            }.Schedule(read);
            if (wakeRequests.IsCreated)
            {
                return wakeRequests.Dispose(woken);
            }

            return woken;
        }
    }
}
