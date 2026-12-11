using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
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
        private EntityQuery wheels;
        private EntityQuery modelColliders;
        private EntityQuery modelGroups;
        private EntityPhysicsInput entities;

        private NativeReference<int> staticsChanged;

        public void OnCreate(ref SystemState state)
        {
            state.EntityManager.CreateSingleton(PhysicsStep.Default);
            state.EntityManager.CreateSingleton(default(ModelColliderStepGroups));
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
            wheels = state.GetEntityQuery(ComponentType.ReadOnly<EntityWheel>(), ComponentType.ReadWrite<EntityWheelState>(),
                ComponentType.ReadOnly<PhysicsWorldIndex>());
            wheels.SetSharedComponentFilter(PhysicsWorldIndex.Default);
            modelColliders = state.GetEntityQuery(ComponentType.ReadOnly<ModelColliderBinding>());
            modelGroups = state.GetEntityQuery(ComponentType.ReadWrite<ModelColliderStepGroups>());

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
            JobHandle dependency = state.Dependency;
            if (current->IncludeEntityBodies)
            {
                ModelColliderStepGroups groups = TakeModelGroups(ref state, ref dependency);
                entities.DynamicCount = entities.Dynamics.CalculateEntityCount();
                entities.StaticCount = entities.Statics.CalculateEntityCount();
                entities.JointCount = entities.Joints.CalculateEntityCount();
                if (!entities.IsEmpty)
                {
                    entities.Handles.Update(ref state);
                    entities.StepAllocator = state.WorldUpdateAllocator;
                    entities.Gravity = current->Store->gravity;
                    input = entities;
                    input.HasWheels = !wheels.IsEmptyIgnoreFilter;
                    if (input.HasWheels)
                    {
                        input.WheelSolver = new Unity.Physics.Dynamics.Vehicles.EntityWheelSolver
                        {
                            Wheels = wheels,
                            InputType = state.GetComponentTypeHandle<EntityWheel>(isReadOnly: true),
                            OutputType = state.GetComponentTypeHandle<EntityWheelState>(),
                            Entities = state.GetEntityTypeHandle(),
                            Mounts = groups.Wheels,
                            StartVelocities = state.GetComponentLookup<PhysicsVelocity>(isReadOnly: true),
                            Allocator = state.WorldUpdateAllocator,
                        };
                    }

                    input.ColliderFilters = ScheduleModelFilters(ref state, groups.Leaves, ref dependency);
                }
            }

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

        private ModelColliderStepGroups TakeModelGroups(ref SystemState state, ref JobHandle dependency)
        {
            ModelColliderStepGroups groups = modelGroups.GetSingleton<ModelColliderStepGroups>();
            if (!groups.Leaves.IsCreated && !groups.Wheels.IsCreated)
                return default;

            modelGroups.SetSingleton(default(ModelColliderStepGroups));
            dependency = JobHandle.CombineDependencies(dependency, groups.Ready);
            if (groups.EntityOrderVersion != state.EntityManager.EntityOrderVersion)
                return default;

            return groups;
        }

        private ModelColliderFilters ScheduleModelFilters(ref SystemState state,
            UnsafeParallelHashMap<Entity, ModelColliderGroup> groups, ref JobHandle dependency)
        {
            int count = modelColliders.CalculateEntityCount();
            if (count == 0)
                return default;

            var shapes = new UnsafeParallelHashMap<Entity, ModelColliderEntry>(count, state.WorldUpdateAllocator);
            var proxies = new UnsafeParallelHashMap<ulong, byte>(count, state.WorldUpdateAllocator);
            dependency = new IndexModelColliders
            {
                Shapes = shapes.AsParallelWriter(),
                Proxies = proxies.AsParallelWriter(),
                Groups = groups,
            }.ScheduleParallel(modelColliders, dependency);
            return new ModelColliderFilters { Shapes = shapes, Proxies = proxies };
        }

        [BurstCompile]
        private partial struct IndexModelColliders : IJobEntity
        {
            internal UnsafeParallelHashMap<Entity, ModelColliderEntry>.ParallelWriter Shapes;
            internal UnsafeParallelHashMap<ulong, byte>.ParallelWriter Proxies;
            internal UnsafeParallelHashMap<Entity, ModelColliderGroup> Groups;

            private void Execute(Entity entity, in ModelColliderBinding binding)
            {
                ModelColliderGroup group = default;
                if (Groups.IsCreated)
                    Groups.TryGetValue(entity, out group);

                Shapes.TryAdd(entity, new ModelColliderEntry { NativeId = binding.NativeId, Group = group });
                if (binding.NativeQueryProxy && binding.NativeId != 0)
                    Proxies.TryAdd(binding.NativeId, 0);
            }
        }

        private static void DisableStockSystem<T>(ref SystemState state)
            where T : unmanaged, ISystem
        {
            SystemHandle system = state.WorldUnmanaged.GetExistingUnmanagedSystem<T>();
            state.WorldUnmanaged.ResolveSystemStateRef(system).Enabled = false;
        }
    }
}
