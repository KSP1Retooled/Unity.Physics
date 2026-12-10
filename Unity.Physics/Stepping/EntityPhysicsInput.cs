using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Entities;
using Unity.Jobs;
using Unity.Mathematics;
using Unity.Physics.Systems;
using Unity.Physics.Dynamics.Vehicles;
using Unity.Transforms;
using BuildJobs = Unity.Physics.Systems.PhysicsWorldBuilder.Jobs;

namespace Unity.Physics.Stepping;

internal struct EntityPhysicsInput
{
    internal EntityQuery Dynamics;
    internal EntityQuery Statics;
    internal EntityQuery Joints;

    internal int DynamicCount;
    internal int StaticCount;
    internal int JointCount;
    internal float3 Gravity;
    internal AllocatorManager.AllocatorHandle StepAllocator;
    internal PhysicsWorldData.PhysicsWorldComponentHandles Handles;
    internal EntityWheelSolver WheelSolver;
    internal bool HasWheels;
    internal ModelColliderFilters ColliderFilters;

    internal readonly bool IsEmpty => DynamicCount == 0 && StaticCount == 0 && JointCount == 0;

    internal static EntityQuery GetDynamics(ref SystemState state)
    {
        using var builder = new EntityQueryBuilder(Allocator.Temp)
            .WithAll<PhysicsWorldIndex, LocalTransform, PhysicsVelocity, Simulate>()
            .WithNone<Parent>()
            .WithOptions(EntityQueryOptions.IgnoreComponentEnabledState);
        EntityQuery query = state.GetEntityQuery(builder);
        query.SetSharedComponentFilter(PhysicsWorldIndex.Default);
        return query;
    }

    internal JobHandle ScheduleBodies(ref PhysicsWorld world, int nativeDynamics, int nativeStatics,
        float deltaTime, JobHandle dependency)
    {
        JobHandle bodies = dependency;
        JobHandle motions = dependency;
        if (DynamicCount > 0)
        {
            var indices = Dynamics.CalculateBaseEntityIndexArrayAsync(StepAllocator, dependency, out var indexed);
            bodies = ScheduleRigidBodies(ref world, nativeDynamics, Dynamics, indices, indexed);
            motions = new BuildJobs.CreateMotions
            {
                LocalTransformType = Handles.LocalTransformType,
                PhysicsVelocityType = Handles.PhysicsVelocityType,
                PhysicsMassType = Handles.PhysicsMassType,
                PhysicsMassOverrideType = Handles.PhysicsMassOverrideType,
                PhysicsDampingType = Handles.PhysicsDampingType,
                PhysicsGravityFactorType = Handles.PhysicsGravityFactorType,
                SimulateType = Handles.SimulateType,
                ForcesType = Handles.BodyForcesType,
                ControlType = Handles.BodyPhysicsControlType,
                FirstMotionIndex = nativeDynamics,
                UseStepForces = true,
                StepGravity = Gravity,
                StepTime = deltaTime,
                MotionDatas = world.MotionDatas,
                MotionVelocities = world.MotionVelocities,
                ChunkBaseEntityIndices = indices,
            }.ScheduleParallel(Dynamics, indexed);
        }

        if (StaticCount > 0)
        {
            var indices = Statics.CalculateBaseEntityIndexArrayAsync(StepAllocator, bodies, out var indexed);
            bodies = ScheduleRigidBodies(ref world, world.NumDynamicBodies + nativeStatics, Statics, indices, indexed);
        }

        return JobHandle.CombineDependencies(bodies, motions);
    }

    private JobHandle ScheduleRigidBodies(ref PhysicsWorld world, int firstBody, EntityQuery query,
        NativeArray<int> indices, JobHandle dependency)
    {
        return new BuildJobs.CreateRigidBodies
        {
            EntityType = Handles.EntityType,
            LocalToWorldType = Handles.LocalToWorldType,
            ParentType = Handles.ParentType,
            LocalTransformType = Handles.LocalTransformType,
            PhysicsColliderType = Handles.PhysicsColliderType,
            PhysicsCustomTagsType = Handles.PhysicsCustomTagsType,
            ControlType = Handles.BodyPhysicsControlType,
            PhysicsSolverTypeType = Handles.PhysicsSolverTypeType,
            FirstBodyIndex = firstBody,
            RigidBodies = world.Bodies,
            EntityBodyIndexMap = world.CollisionWorld.EntityBodyIndexMap.AsParallelWriter(),
            ChunkBaseEntityIndices = indices,
        }.ScheduleParallel(query, dependency);
    }

    internal JobHandle ScheduleJoints(ref PhysicsWorld world, JobHandle allocated, JobHandle bodies)
    {
        if (JointCount == 0)
        {
            return allocated;
        }

        var indices = Joints.CalculateBaseEntityIndexArrayAsync(StepAllocator, bodies, out var indexed);
        return new BuildJobs.CreateJoints
        {
            ConstrainedBodyPairComponentType = Handles.PhysicsConstrainedBodyPairType,
            JointComponentType = Handles.PhysicsJointType,
            SolverTypeComponentType = Handles.PhysicsSolverTypeType,
            BreakLimitsType = Handles.BodyJointBreakLimitsType,
            EntityType = Handles.EntityType,
            NumDynamicBodies = world.NumDynamicBodies,
            EntityBodyIndexMap = world.CollisionWorld.EntityBodyIndexMap,
            EntityJointIndexMap = world.DynamicsWorld.EntityJointIndexMap.AsParallelWriter(),
            Joints = world.DynamicsWorld.InternalJointsList,
            ChunkBaseEntityIndices = indices,
        }.ScheduleParallel(Joints, JobHandle.CombineDependencies(allocated, indexed));
    }
}
