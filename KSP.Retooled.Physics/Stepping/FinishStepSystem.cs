using Unity.Burst;
using Unity.Entities;
using Unity.Jobs;
using Unity.Physics;
using Unity.Physics.Stepping;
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
        private PhysicsWorldExporter.ExportPhysicsWorldTypeHandles exportHandles;

        public void OnCreate(ref SystemState state)
        {
            state.GetEntityQuery(ComponentType.ReadWrite<PhysicsCollider>());
            state.GetEntityQuery(ComponentType.ReadOnly<PhysicsWorldSingleton>());
            simulations = state.GetEntityQuery(ComponentType.ReadWrite<SimulationSingleton>());
            dynamics = EntityPhysicsInput.GetDynamics(ref state);
            exportHandles = new PhysicsWorldExporter.ExportPhysicsWorldTypeHandles(ref state);
        }

        [BurstCompile]
        public void OnUpdate(ref SystemState state)
        {
            // Reading the singleton would also wait for cleanup. Start post-solve work with the prepared step.
            JobHandle dependency = state.Dependency;
            var export = PrepareExport(ref state, ref dependency);
            float deltaTime = state.WorldUnmanaged.Time.DeltaTime;
            if (StepEntryPoints.FinishPreparedStep(deltaTime, &dependency, &export) == 0)
            {
                state.CompleteDependency();
                Simulation simulation = simulations.GetSingleton<SimulationSingleton>().AsSimulation();
                StepEntryPoints.FinishStep(&simulation, deltaTime, &dependency, &export);
            }

            state.Dependency = default;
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
