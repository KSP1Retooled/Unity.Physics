using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Mathematics;
using Unity.Physics.Store.Bodies;
using Unity.Physics.Store.Joints;
using Unity.Physics.Store.Memory;
using Unity.Physics.Store.Versions;
using Unity.Physics.Store.World;
using Unity.Physics.Dynamics.Joint.Translation;
using Unity.Physics.Dynamics.Joint.Grouping;

namespace Unity.Physics.Dynamics.Joint.Loads
{
    internal static unsafe partial class JointLoads
    {
        internal static bool IsAsleep(Body* body)
        {
            const BodyFlags resting = BodyFlags.Static | BodyFlags.Kinematic | BodyFlags.Sleeping;
            return body == null || (StoreMemory.Row(body)->flags & resting) != 0;
        }

        internal static bool IsAsleep(JointData* joint)
        {
            return IsAsleep(joint->body0) && IsAsleep(joint->body1);
        }

        /// <summary>
        /// Convert impulse events to world-space forces and torques in place, one stream bucket per work item.
        /// </summary>
        [BurstCompile]
        internal unsafe struct RotateJointImpulsesJob : IJobParallelForDefer
        {
            public NativeStream.Reader Events;

            [NativeDisableUnsafePtrRestriction]
            public WorldData* World;

            [ReadOnly]
            public NativeArray<JointGroup> Groups;

            public float DeltaTime;

            public void Execute(int bucket)
            {
                float scale = 1.0f / DeltaTime;
                NativeStream.Reader reader = Events;
                int count = reader.BeginForEachIndex(bucket);
                for (int i = 0; i < count; i++)
                {
                    ImpulseEventData* impulse = (ImpulseEventData*)reader.ReadUnsafePtr(sizeof(ImpulseEventData));
                    if (impulse->EntityOwned)
                    {
                        continue;
                    }

                    bool grouped = impulse->JointEntity.Version == JointGroup.EntityVersion;
                    JointData* joint = World->joints[grouped ? Groups[impulse->JointEntity.Index].Leader : impulse->JointEntity.Index];
                    quaternion frame = impulse->Type == ConstraintType.Linear ? JointConstraints.WorldRotation0(joint) : JointConstraints.WorldRotation1(joint);
                    impulse->Impulse = math.rotate(frame, impulse->Impulse) * scale;
                }

                reader.EndForEachIndex();
            }
        }

        /// <summary>
        /// Sum converted impulse events in solver order. Negate body A's load to report the owner's load.
        /// </summary>
        [BurstCompile]
        internal struct SumJointImpulsesJob : IJob
        {
            public NativeStream.Reader Events;

            public NativeArray<JointLoad> JointLoads;

            public NativeArray<JointLoad> GroupLoads;

            public void Execute()
            {
                for (int bucket = 0; bucket < Events.ForEachCount; bucket++)
                {
                    int count = Events.BeginForEachIndex(bucket);
                    for (int i = 0; i < count; i++)
                    {
                        ImpulseEventData impulse = Events.Read<ImpulseEventData>();
                        if (impulse.EntityOwned)
                        {
                            continue;
                        }

                        bool grouped = impulse.JointEntity.Version == JointGroup.EntityVersion;
                        NativeArray<JointLoad> loads = grouped ? GroupLoads : JointLoads;
                        JointLoad load = loads[impulse.JointEntity.Index];
                        if (impulse.Type == ConstraintType.Linear)
                        {
                            load.Force -= impulse.Impulse;
                            if (impulse.IsConfigurableLimit)
                            {
                                load.LimitForce -= impulse.Impulse;
                            }
                        }
                        else
                        {
                            load.Torque -= impulse.Impulse;
                            if (impulse.IsConfigurableLimit)
                            {
                                load.LimitTorque -= impulse.Impulse;
                            }
                        }

                        loads[impulse.JointEntity.Index] = load;
                    }

                    Events.EndForEachIndex();
                }
            }
        }
    }
}
