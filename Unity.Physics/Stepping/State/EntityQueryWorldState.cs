using Unity.Burst;
using Unity.Collections;
using Unity.Entities;
using Unity.Jobs;
using Unity.Mathematics;

namespace Unity.Physics.Stepping.State;

internal struct EntityQueryWorldState
{
    private PhysicsWorld world;
    private NativeReference<int> rebuild;
    internal readonly EntityColliderWorld Publication => new()
    {
        IsCreated = true,
        Snapshot = new PhysicsWorldSingleton { PhysicsWorld = world },
    };

    internal void Schedule(in PhysicsWorld solved, in BodyPartition bodies, JobHandle dependency, ref JobHandle pending)
    {
        int count = bodies.entityDynamics + bodies.entityStatics;
        if (!rebuild.IsCreated)
        {
            world = new PhysicsWorld(0, 0, 0);
            rebuild = new NativeReference<int>(1, Allocator.Persistent);
        }

        world.Reset(count, 0, 0);
        JobHandle copied = new CopyBodies
        {
            Source = solved.Bodies,
            Destination = world.Bodies,
            BodyIndices = world.CollisionWorld.EntityBodyIndexMap.AsParallelWriter(),
            Dynamics = bodies.entityDynamics,
            FirstDynamic = bodies.dynamicIndices.Length,
            FirstStatic = solved.NumDynamicBodies + bodies.staticIndices.Length,
        }.Schedule(count, 64, dependency);
        pending = JobHandle.CombineDependencies(pending, copied);
        JobHandle built = world.CollisionWorld.ScheduleBuildBroadphaseJobs(ref world, 0f, float3.zero,
            rebuild.AsReadOnly(), copied);
        pending = JobHandle.CombineDependencies(pending, built);
    }

    internal void Dispose()
    {
        if (!rebuild.IsCreated)
            return;

        world.Dispose();
        rebuild.Dispose();
    }

    [BurstCompile]
    private struct CopyBodies : IJobParallelFor
    {
        [ReadOnly] internal NativeArray<RigidBody> Source;
        [WriteOnly] internal NativeArray<RigidBody> Destination;
        internal NativeParallelHashMap<Entity, int>.ParallelWriter BodyIndices;
        internal int Dynamics;
        internal int FirstDynamic;
        internal int FirstStatic;

        public void Execute(int index)
        {
            int source = FirstDynamic + index;
            if (index >= Dynamics)
                source = FirstStatic + index - Dynamics;

            RigidBody body = Source[source];
            Destination[index] = body;
            BodyIndices.TryAdd(body.Entity, index);
        }
    }
}
