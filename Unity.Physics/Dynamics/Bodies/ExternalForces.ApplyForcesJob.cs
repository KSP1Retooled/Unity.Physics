using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Entities;
using Unity.Jobs;
using Unity.Mathematics;
using Unity.Physics.Dynamics.Bodies;
using Unity.Physics.Store.Bodies;
using Unity.Physics.Store.Shapes;
using Unity.Physics.Store.World;
using Unity.Physics.Stepping;
using Unity.Physics.Collision.Colliders.Building;
using Unity.Physics.Dynamics.Joint.Translation;
using System.Threading;

namespace Unity.Physics.Dynamics.Bodies
{
    internal static unsafe partial class ExternalForces
    {
        /// <summary>
        /// Apply forces, gravity, damping and velocity limits before solving, matching PhysX semi-implicit integration.
        /// Pass zero gravity to Unity Physics to avoid applying it twice.
        /// </summary>
        [BurstCompile]
        internal unsafe struct ApplyForcesJob : IJobParallelFor
        {
            [NativeDisableUnsafePtrRestriction]
            public BodyData* Bodies;

            public float3 Gravity;
            public float DeltaTime;

            public void Execute(int index)
            {
                NoteManagedRun();

                ref BodyData body = ref Bodies[index];
                if ((body.flags & BodyFlags.ArticulationLink) != 0)
                {
                    return;
                }

                const BodyFlags immobile = BodyFlags.Static | BodyFlags.Kinematic;
                if ((body.flags & immobile) != 0 || (body.flags & BodyFlags.Simulated) == 0)
                {
                    *body.forces = default;
                    return;
                }

                if ((body.flags & BodyFlags.Sleeping) != 0)
                {
                    return;
                }

                PhysicsVelocity velocity = *body.velocity;
                body.forces->Consume(ref velocity, in *body.mass, body.pose->Rotation, DeltaTime);

                if ((body.flags & BodyFlags.Gravity) != 0)
                {
                    velocity.Linear += Gravity * DeltaTime;
                }

                velocity.Linear *= math.max(1.0f - body.damping->Linear * DeltaTime, 0.0f);
                velocity.Angular *= math.max(1.0f - body.damping->Angular * DeltaTime, 0.0f);

                velocity.Linear = ClampLength(velocity.Linear, body.limits->MaxLinearVelocity);
                velocity.Angular = ClampLength(velocity.Angular, body.limits->MaxAngularVelocity);
                *body.velocity = velocity;
            }

            /// <summary>Burst omits this method, so the counter increases only when the job runs in Mono.</summary>
            [BurstDiscard]
            private static void NoteManagedRun()
            {
                Interlocked.Increment(ref managedJobRuns);
            }

            internal static float3 ClampLength(float3 value, float limit)
            {
                float squared = math.lengthsq(value);
                return squared > limit * limit ? value * (limit / math.sqrt(squared)) : value;
            }
        }
    }
}
