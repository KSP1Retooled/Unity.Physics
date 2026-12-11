using Unity.Burst;
using KSP.Retooled.Physics.Reports;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Entities;
using Unity.Jobs;
using Unity.Physics;
using Unity.Physics.Stepping;
using Unity.Physics.Stepping.State;
using Unity.Physics.Systems;

namespace KSP.Retooled.Physics.Stepping
{
    /// <summary>Writes the solved world back to the store and the entity-owned bodies.</summary>
    [BurstCompile]
    [UpdateInGroup(typeof(PhysicsSystemGroup))]
    [UpdateAfter(typeof(PhysicsSimulationGroup))]
    [UpdateBefore(typeof(AfterPhysicsSystemGroup))]
    internal unsafe partial struct FinishStepSystem : ISystem
    {
        private EntityQuery simulations;
        private EntityQuery dynamics;
        private EntityQuery contactReceivers;
        private EntityQuery breakableJoints;
        private EntityQuery callbacks;
        private EntityQuery entityQueries;
        private bool publishedEntityQueries;
        private EntityQueryWorldState entityQueryWorld;
        private PhysicsWorldExporter.ExportPhysicsWorldTypeHandles exportHandles;

        public void OnCreate(ref SystemState state)
        {
            state.GetEntityQuery(ComponentType.ReadWrite<PhysicsCollider>());
            state.GetEntityQuery(ComponentType.ReadOnly<PhysicsWorldSingleton>());
            state.EntityManager.CreateSingleton(default(BodyPhysicsCallbacks));
            state.EntityManager.CreateSingleton(default(EntityColliderWorld));
            callbacks = state.GetEntityQuery(ComponentType.ReadWrite<BodyPhysicsCallbacks>());
            entityQueries = state.GetEntityQuery(ComponentType.ReadWrite<EntityColliderWorld>());
            simulations = state.GetEntityQuery(ComponentType.ReadWrite<SimulationSingleton>());
            dynamics = EntityPhysicsInput.GetDynamics(ref state);
            using var contacts = new EntityQueryBuilder(Unity.Collections.Allocator.Temp)
                .WithAllRW<BodyContactEvent>()
                .WithAllRW<PendingBodyContact>()
                .WithAllRW<ContactInbox>();
            contactReceivers = state.GetEntityQuery(contacts);
            using var joints = new EntityQueryBuilder(Unity.Collections.Allocator.Temp)
                .WithAllRW<BodyJointBreak>()
                .WithAll<BodyJointBreakLimits>()
                .WithOptions(EntityQueryOptions.IgnoreComponentEnabledState);
            breakableJoints = state.GetEntityQuery(joints);
            exportHandles = new PhysicsWorldExporter.ExportPhysicsWorldTypeHandles(ref state);
        }

        public void OnDestroy(ref SystemState state)
        {
            entityQueryWorld.Dispose();
        }

        [BurstCompile]
        public void OnUpdate(ref SystemState state)
        {
            // Reading the singleton would also wait for cleanup. Start post-solve work with the prepared step.
            JobHandle dependency = state.Dependency;
            var export = PrepareExport(ref state, ref dependency);
            var stepper = StepEntryPoints.Current;
            if (stepper->IncludeEntityBodies)
            {
                PrepareCallbacks(ref state, ref export);
                if (publishedEntityQueries)
                {
                    entityQueries.SetSingleton(default(EntityColliderWorld));
                    publishedEntityQueries = false;
                }

                if (stepper->HasEntityBodies)
                    export.QueryWorld = (EntityQueryWorldState*)UnsafeUtility.AddressOf(ref entityQueryWorld);
            }

            float deltaTime = state.WorldUnmanaged.Time.DeltaTime;
            if (StepEntryPoints.FinishPreparedStep(deltaTime, &dependency, &export) == 0)
            {
                state.CompleteDependency();
                Simulation simulation = simulations.GetSingleton<SimulationSingleton>().AsSimulation();
                StepEntryPoints.FinishStep(&simulation, deltaTime, &dependency, &export);
            }

            if (export.QueryWorld != null)
            {
                EntityColliderWorld publication = entityQueryWorld.Publication;
                publication.EntityOrderVersion = state.EntityManager.EntityOrderVersion;
                entityQueries.SetSingleton(publication);
                publishedEntityQueries = true;
            }

            state.Dependency = default;
        }

        private void PrepareCallbacks(ref SystemState state, ref StepEntryPoints.EntityMotionExport export)
        {
            ref BodyPhysicsCallbacks output = ref callbacks.GetSingletonRW<BodyPhysicsCallbacks>().ValueRW;
            output = new BodyPhysicsCallbacks { Step = output.Step + 1 };
            int jointChunks = breakableJoints.CalculateChunkCount();
            if (jointChunks != 0)
            {
                output.JointBreaks = new NativeStream(jointChunks, state.WorldUpdateAllocator);
                export.JointBreaks = new EntityJointBreaks
                {
                    Enabled = true,
                    Joints = breakableJoints,
                    Breaks = state.GetComponentLookup<BodyJointBreak>(),
                    BreakType = state.GetComponentTypeHandle<BodyJointBreak>(),
                    LimitType = state.GetComponentTypeHandle<BodyJointBreakLimits>(isReadOnly: true),
                    Entities = state.GetEntityTypeHandle(),
                    Notifications = output.JointBreaks,
                };
            }

            int contactChunks = contactReceivers.CalculateChunkCount();
            if (contactChunks != 0)
            {
                output.Contacts = new NativeStream(contactChunks, state.WorldUpdateAllocator);
                export.Contacts = new MixedContactCapture
                {
                    Enabled = true,
                    Receivers = contactReceivers,
                    Inboxes = state.GetComponentLookup<ContactInbox>(),
                    Pending = state.GetBufferLookup<PendingBodyContact>(),
                    EventType = state.GetBufferTypeHandle<BodyContactEvent>(),
                    PendingType = state.GetBufferTypeHandle<PendingBodyContact>(),
                    Entities = state.GetEntityTypeHandle(),
                    Notifications = output.Contacts,
                };
            }
        }

        private StepEntryPoints.EntityMotionExport PrepareExport(ref SystemState state, ref JobHandle dependency)
        {
            var current = StepEntryPoints.Current;
            if (current->EntityDynamicCount == 0)
            {
                return default;
            }

            exportHandles.Update(ref state);
            var indices = dynamics.CalculateBaseEntityIndexArrayAsync(state.WorldUpdateAllocator, dependency,
                out dependency);
            return new StepEntryPoints.EntityMotionExport
            {
                Enabled = true,
                Bodies = dynamics,
                Job = new PhysicsWorldExporter.ExportDynamicBodiesJob
                {
                    FirstMotionIndex = current->NativeDynamicCount,
                    LocalTransformType = exportHandles.LocalTransformType,
                    VelocityType = exportHandles.PhysicsVelocityType,
                    SimulateType = exportHandles.SimulateType,
                    ChunkBaseEntityIndices = indices,
                },
            };
        }
    }
}
