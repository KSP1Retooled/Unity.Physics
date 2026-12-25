using Unity.Burst;
using System.Threading;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Mathematics;
using Unity.Physics.Store.Bodies;
using Unity.Physics.Store.Joints;
using Unity.Physics.Store.Memory;
using Unity.Physics.Store.World;
using Unity.Physics.Stepping;
using Unity.Physics.Dynamics.Joint.Translation;
using Unity.Physics.Dynamics.Bodies;
using Unity.Physics.Dynamics.Contacts;
using static Unity.Physics.Dynamics.Contacts.ManifoldRecords;

namespace Unity.Physics.Dynamics.Sleep
{
    internal static partial class WakePropagation
    {
        [BurstCompile]
        internal unsafe struct ApplyMixedWakesJob : IJobParallelFor
        {
            [NativeDisableUnsafePtrRestriction] public BodyData* Bodies;
            [NativeDisableUnsafePtrRestriction] public int* Requests;
            [NativeDisableUnsafePtrRestriction] public MotionVelocity* Motions;
            [ReadOnly] public NativeArray<int> DynamicIndices;

            public void Execute(int index)
            {
                if (Requests[index + 1] == 0)
                {
                    return;
                }

                BodyData* body = Bodies + DynamicIndices[index];
                BodyKinematics.Wake(body);
                if ((body->flags & BodyFlags.Kinematic) == 0)
                {
                    Motions[index].InverseMass = body->mass->InverseMass;
                    Motions[index].InverseInertia = body->mass->InverseInertia;
                }

                Interlocked.Exchange(ref Requests[0], 1);
            }
        }

        [BurstCompile]
        internal unsafe struct RequestEntityJointWakesJob : IJobParallelFor
        {
            [NativeDisableUnsafePtrRestriction] public UnsafeList<Unity.Physics.Joint>* Joints;
            [NativeDisableUnsafePtrRestriction] public int* Requests;
            [NativeDisableUnsafePtrRestriction] public MotionVelocity* Motions;
            [NativeDisableUnsafePtrRestriction] public BodyData* Bodies;
            [ReadOnly] public NativeArray<int> NativeDynamics;
            public int DynamicCount;
            public float3 GravityStep;

            public void Execute(int index)
            {
                BodyIndexPair pair = Joints->Ptr[index].BodyPair;
                if (!pair.IsValid)
                    return;

                Request(pair.BodyIndexA, pair.BodyIndexB);
                Request(pair.BodyIndexB, pair.BodyIndexA);
            }

            private void Request(int native, int entity)
            {
                if (native >= NativeDynamics.Length || entity < NativeDynamics.Length || entity >= DynamicCount)
                    return;

                ref BodyData body = ref Bodies[NativeDynamics[native]];
                if ((body.flags & BodyFlags.Sleeping) != 0
                    && EntityMoves(in Motions[entity], GravityStep, body.sleep->Threshold))
                    Interlocked.Exchange(ref Requests[native + 1], 1);
            }
        }

        /// <summary>
        /// Whether an entity body moves enough to wake a sleeping native body. An entity body never sleeps, so one that
        /// only rests on the native body must not keep it awake.
        /// </summary>
        /// <param name="motion">The motion of the entity body, which already includes this step's gravity.</param>
        /// <param name="gravityStep">The velocity that gravity adds in this step.</param>
        /// <param name="sleepThreshold">The energy per mass below which the native body may fall asleep.</param>
        internal static bool EntityMoves(in MotionVelocity motion, float3 gravityStep, float sleepThreshold)
        {
            if (motion.InverseMass <= 0.0f)
            {
                return math.any(motion.LinearVelocity != float3.zero) || math.any(motion.AngularVelocity != float3.zero);
            }

            // Whatever holds a resting body up acts either in the solver, or before it as an entity wheel does.
            // The motion no longer has its gravity factor here. A body with another factor than one counts as moving.
            float3 withoutGravity = motion.LinearVelocity - gravityStep;
            float linear = math.min(math.lengthsq(motion.LinearVelocity), math.lengthsq(withoutGravity));
            float3 inertia = math.select(float3.zero, 1.0f / motion.InverseInertia, motion.InverseInertia > 0.0f);
            float angular = math.dot(motion.AngularVelocity * motion.AngularVelocity, inertia) * motion.InverseMass;

            // A steady push adds only a little velocity in one step, so use a tenth of the speed that lets a body sleep.
            const float restingEnergy = 0.01f;
            return 0.5f * (linear + angular) > restingEnergy * sleepThreshold;
        }

        /// <summary>
        /// Wake sleeping bodies reached through contacts or joints from awake bodies before solving.
        /// Read contact buckets directly so that Jacobian construction need not wait for merging.
        /// </summary>
        [BurstCompile]
        internal unsafe struct WakeTouchedBodiesJob : IJob
        {
            [NativeDisableUnsafePtrRestriction]
            public WorldData* World;

            /// <summary>Counts the buckets filled during this step.</summary>
            [ReadOnly]
            public NativeReference<int> Filled;

            [ReadOnly]
            [NativeDisableContainerSafetyRestriction]
            public NativeList<ContactBuckets.ContactBucket> Buckets;

            [ReadOnly]
            public NativeArray<int> DynamicIndices;

            [NativeDisableUnsafePtrRestriction]
            public MotionVelocity* Motions;

            [NativeDisableUnsafePtrRestriction]
            public int* MixedWakes;

            public void Execute()
            {
                // Bodies connected by joints were already woken at the start of the step. Here, only a contact can cause
                // another body to start waking.
                bool wakes = MixedWakes != null && *MixedWakes != 0;
                for (int bucket = 0; bucket < Filled.Value; bucket++)
                {
                    wakes |= Buckets[bucket].Wakes;
                }

                if (!wakes)
                {
                    return;
                }

                bool woke = true;
                bool any = false;
                while (woke)
                {
                    woke = WakeThroughContacts();
                    woke |= WakeJointedBodiesJob.WakeThroughJoints(World);
                    any |= woke;
                }

                if (any)
                {
                    ReleaseWokenMotions();
                }
            }

            private bool WakeThroughContacts()
            {
                bool woke = false;
                for (int bucket = 0; bucket < Filled.Value; bucket++)
                {
                    UnsafeList<ManifoldRecord> records = Buckets[bucket].Records;
                    for (int i = 0; i < records.Length; i++)
                    {
                        ManifoldRecord record = records[i];
                        if (record.Touching && !record.Trigger)
                        {
                            woke |= WakeFrom(World->bodies + record.RowA, World->bodies + record.RowB);
                            woke |= WakeFrom(World->bodies + record.RowB, World->bodies + record.RowA);
                        }
                    }
                }

                return woke;
            }

            /// <summary>
            /// Returns whether a contact can wake either body, using their states when the contacts were read.
            /// </summary>
            internal static bool Wakes(BodyData* a, BodyData* b)
            {
                bool sleepingA = (a->flags & BodyFlags.Sleeping) != 0;
                bool sleepingB = (b->flags & BodyFlags.Sleeping) != 0;
                return (sleepingB && Moves(a)) || (sleepingA && Moves(b));
            }

            private static bool WakeFrom(BodyData* source, BodyData* target)
            {
                if ((target->flags & BodyFlags.Sleeping) == 0 || !Moves(source))
                {
                    return false;
                }

                BodyKinematics.Wake(target);
                return true;
            }

            private static bool Moves(BodyData* body)
            {
                const BodyFlags resting = BodyFlags.Static | BodyFlags.Sleeping;
                if ((body->flags & resting) != 0)
                {
                    return false;
                }

                return (body->flags & BodyFlags.Kinematic) == 0 || (body->flags & BodyFlags.HasKinematicTarget) != 0;
            }

            /// <summary>
            /// Restores mass and inertia for bodies that have woken. Sleeping bodies were built with infinite mass. The
            /// solver does not read their motion masses until after this job.
            /// </summary>
            private void ReleaseWokenMotions()
            {
                for (int i = 0; i < DynamicIndices.Length; i++)
                {
                    BodyData* body = World->bodies + DynamicIndices[i];
                    const BodyFlags held = BodyFlags.Kinematic | BodyFlags.Sleeping;
                    if ((body->flags & held) == 0)
                    {
                        Motions[i].InverseMass = body->mass->InverseMass;
                        Motions[i].InverseInertia = body->mass->InverseInertia;
                    }
                }
            }
        }
    }
}
