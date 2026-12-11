using Unity.Burst;
using Unity.Collections;
using Unity.Entities;
using Unity.Jobs;
using Unity.Physics;
using Unity.Physics.Stepping;
using Unity.Physics.Systems;
using Unity.Transforms;

namespace KSP.Retooled.Physics.Stepping
{
    /// <summary>Builds one solver world from the engine's native store and the default scene's ECS bodies.</summary>
    [BurstCompile]
    [UpdateInGroup(typeof(PhysicsInitializeGroup))]
    [CreateAfter(typeof(BuildPhysicsWorld))]
    [CreateAfter(typeof(ExportPhysicsWorld))]
    internal unsafe partial struct BuildBodyWorldSystem : ISystem
    {
        private EntityQuery settings;
        private EntityQuery worlds;
        private EntityPhysicsInput entities;

        private NativeReference<int> staticsChanged;

        public void OnCreate(ref SystemState state)
        {
            state.EntityManager.CreateSingleton(PhysicsStep.Default);
            state.GetEntityQuery(ComponentType.ReadWrite<PhysicsCollider>());
            settings = state.GetEntityQuery(ComponentType.ReadWrite<PhysicsStep>());
            worlds = state.GetEntityQuery(ComponentType.ReadWrite<PhysicsWorldSingleton>());

            entities.Dynamics = EntityPhysicsInput.GetDynamics(ref state);
            using var staticBuilder = new EntityQueryBuilder(Allocator.Temp)
                .WithAll<PhysicsWorldIndex, LocalTransform, PhysicsCollider>()
                .WithNone<PhysicsVelocity, Parent>();
            entities.Statics = state.GetEntityQuery(staticBuilder);
            entities.Statics.SetSharedComponentFilter(PhysicsWorldIndex.Default);

            using var jointBuilder = new EntityQueryBuilder(Allocator.Temp)
                .WithAll<PhysicsWorldIndex, PhysicsConstrainedBodyPair, PhysicsJoint>()
                .WithNone<BodyJointBreak>();
            entities.Joints = state.GetEntityQuery(jointBuilder);
            entities.Joints.SetSharedComponentFilter(PhysicsWorldIndex.Default);
            entities.Handles = new PhysicsWorldData.PhysicsWorldComponentHandles(ref state);

            SystemHandle stockBuild = state.WorldUnmanaged.GetExistingUnmanagedSystem<BuildPhysicsWorld>();
            staticsChanged = state.EntityManager.GetComponentData<BuildPhysicsWorldData>(stockBuild).HaveStaticBodiesChanged;
            DisableStockSystem<BuildPhysicsWorld>(ref state);
            DisableStockSystem<ExportPhysicsWorld>(ref state);
        }

        [BurstCompile]
        public void OnUpdate(ref SystemState state)
        {
            state.EntityManager.CompleteDependencyBeforeRW<PhysicsWorldSingleton>();
            var current = StepEntryPoints.Current;
            EntityPhysicsInput input = default;
            if (current->IncludeEntityBodies)
            {
                entities.DynamicCount = entities.Dynamics.CalculateEntityCount();
                entities.StaticCount = entities.Statics.CalculateEntityCount();
                entities.JointCount = entities.Joints.CalculateEntityCount();
                if (!entities.IsEmpty)
                {
                    entities.Handles.Update(ref state);
                    entities.StepAllocator = state.WorldUpdateAllocator;
                    entities.Gravity = current->Store->gravity;
                    input = entities;
                }
            }

            JobHandle dependency = state.Dependency;
            StepEntryPoints.BuildWorld(state.WorldUnmanaged.Time.DeltaTime, &dependency, &input);
            if (input.JointCount != 0)
            {
                dependency = JobHandle.CombineDependencies(dependency, current->World.DynamicsWorld.JointsBuilt);
            }

            state.Dependency = dependency;

            settings.SetSingleton(current->Settings);
            worlds.GetSingletonRW<PhysicsWorldSingleton>().ValueRW.PhysicsWorld = current->World;
            staticsChanged.Value = current->StaticsChanged;
        }

        private static void DisableStockSystem<T>(ref SystemState state)
            where T : unmanaged, ISystem
        {
            SystemHandle system = state.WorldUnmanaged.GetExistingUnmanagedSystem<T>();
            state.WorldUnmanaged.ResolveSystemStateRef(system).Enabled = false;
        }
    }
}
