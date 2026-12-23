using System;
using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Mathematics;
using Unity.Physics.Store.Bodies;
using Unity.Physics.Store.World;

namespace Unity.Physics.Stepping.State
{
    /// <summary>
    /// Owns a world with only the native bodies. While the ECS singleton exposes a mixed world, native queries read this
    /// one after a native body changes between steps.
    /// </summary>
    internal unsafe struct NativeQueryWorldState
    {
        internal PhysicsWorld world;
        internal BodyPartition partition;

        // The static tree is kept while the static rows and their version match the last completed build.
        private NativeReference<int> rebuildStatics;
        private NativeList<int> staticRows;
        private uint staticsVersion;
        private bool built;

        internal JobHandle ScheduleBuild(WorldData* store)
        {
            if (!rebuildStatics.IsCreated)
            {
                world = new PhysicsWorld(0, 0, 0);
                partition.InitializeRows();
                partition.Initialize();
                rebuildStatics = new NativeReference<int>(1, Allocator.Persistent);
                staticRows = new NativeList<int>(Allocator.Persistent);
            }

            partition.Rebuild(store);
            bool keepStatics = built && staticsVersion == store->staticsVersion
                && BodyPartition.SameRows(staticRows, partition.staticIndices);
            built = false;
            rebuildStatics.Value = keepStatics ? 0 : 1;
            staticsVersion = store->staticsVersion;
            staticRows.CopyFrom(partition.staticIndices.AsArray());

            world.Reset(partition.StaticCount + 1, partition.DynamicCount, 0);
            var bodies = new StoreBodies.BuildBodiesJob
            {
                Store = store->bodies,
                DynamicIndices = partition.dynamicIndices.AsArray(),
                StaticIndices = partition.staticIndices.AsArray(),
                Bodies = world.Bodies,
                MotionDatas = world.MotionDatas,
                MotionVelocities = world.MotionVelocities,
                BodyIndex = world.CollisionWorld.EntityBodyIndexMap.AsParallelWriter(),
            };
            JobHandle copied = bodies.Schedule(bodies.Count, 64);
            return world.CollisionWorld.ScheduleBuildBroadphaseJobs(ref world, 0.0f, float3.zero,
                rebuildStatics.AsReadOnly(), copied);
        }

        /// <summary>Records that the scheduled build has completed, so that the next one may keep its static tree.</summary>
        internal void FinishBuild()
        {
            built = true;
        }

        internal void Dispose()
        {
            if (!rebuildStatics.IsCreated)
            {
                return;
            }

            world.Dispose();
            partition.DisposeRows();
            partition.Dispose();
            rebuildStatics.Dispose();
            staticRows.Dispose();
        }

        /// <summary>Whether no scheduled job still reads the bodies of the mixed world.</summary>
        internal static bool CanWriteBodies(in PhysicsWorld mixed)
        {
#if ENABLE_UNITY_COLLECTIONS_CHECKS
            try
            {
                mixed.Bodies.GetUnsafePtr();
            }
            catch (InvalidOperationException)
            {
                return false;
            }
#endif
            return true;
        }

        /// <summary>
        /// Gives each native body in the mixed world the collider that its store row has now. A collider refresh frees the
        /// colliders that it replaces, and ECS queries can read the mixed world until the next step. A body that has left
        /// the store loses its collider.
        /// </summary>
        [BurstCompile]
        internal struct RepointCollidersJob : IJob
        {
            [NativeDisableUnsafePtrRestriction]
            public BodyData* Store;
            public int StoreCount;
            public NativeArray<RigidBody> Bodies;
            public int NativeDynamics;
            public int NativeStatics;
            public int FirstStatic;

            public void Execute()
            {
                var rows = new NativeHashMap<int, int>(math.max(StoreCount, 1), Allocator.Temp);
                for (int row = 0; row < StoreCount; row++)
                {
                    rows.TryAdd(IdentityOf(row), row);
                }

                Repoint(rows, 0, NativeDynamics);
                Repoint(rows, FirstStatic, NativeStatics);
            }

            private readonly int IdentityOf(int row)
            {
                uint serial = Store[row].serial;
                return serial != 0 ? (int)serial : -(row + 1);
            }

            private void Repoint(NativeHashMap<int, int> rows, int first, int count)
            {
                for (int i = first; i < first + count; i++)
                {
                    RigidBody body = Bodies[i];
                    body.Collider = rows.TryGetValue(body.Entity.Version, out int row) ? Store[row].collider->Value : default;
                    Bodies[i] = body;
                }
            }
        }
    }
}
