using System.Threading;
using Unity.Burst;
using Unity.Burst.Intrinsics;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Entities;
using Unity.Jobs;
using Unity.Mathematics;

namespace Unity.Physics.Stepping;

internal struct EntityJointBreaks
{
    internal bool Enabled;
    internal EntityQuery Joints;
    internal ComponentLookup<BodyJointBreak> Breaks;
    internal ComponentTypeHandle<BodyJointBreak> BreakType;
    internal ComponentTypeHandle<BodyJointBreakLimits> LimitType;
    internal EntityTypeHandle Entities;
    internal NativeStream Notifications;

    internal void Schedule(NativeStream impulses, float deltaTime, JobHandle dependency, ref JobHandle pending)
    {
        JobHandle collected = dependency;
        if (impulses.IsCreated)
        {
            collected = new Collect
            {
                Impulses = impulses.AsReader(),
                Breaks = Breaks,
            }.ScheduleUnsafe(impulses, 8, dependency);
            pending = JobHandle.CombineDependencies(pending, collected);
        }

        JobHandle resolved = new Resolve
        {
            BreakType = BreakType,
            LimitType = LimitType,
            InverseTime = 1f / deltaTime,
            Entities = Entities,
            Notifications = Notifications.AsWriter(),
        }.ScheduleParallel(Joints, collected);
        pending = JobHandle.CombineDependencies(pending, resolved);
    }

    [BurstCompile]
    private struct Collect : IJobParallelForDefer
    {
        [ReadOnly] internal NativeStream.Reader Impulses;
        [NativeDisableParallelForRestriction] internal ComponentLookup<BodyJointBreak> Breaks;

        public void Execute(int index)
        {
            NativeStream.Reader impulses = Impulses;
            int count = impulses.BeginForEachIndex(index);
            for (int i = 0; i < count; i++)
            {
                ImpulseEventData impulse = impulses.Read<ImpulseEventData>();
                if (!impulse.EntityOwned || !Breaks.HasComponent(impulse.JointEntity))
                    continue;

                ref BodyJointBreak load = ref Breaks.GetRefRW(impulse.JointEntity).ValueRW;
                while (Interlocked.CompareExchange(ref load.Gate, 1, 0) != 0)
                {
                    Common.Pause();
                }

                if (impulse.Type == ConstraintType.Linear)
                    load.LinearImpulse += impulse.Impulse;
                else
                    load.AngularImpulse += impulse.Impulse;

                Volatile.Write(ref load.Gate, 0);
            }

            impulses.EndForEachIndex();
        }
    }

    [BurstCompile]
    private struct Resolve : IJobChunk
    {
        internal ComponentTypeHandle<BodyJointBreak> BreakType;
        [ReadOnly] internal EntityTypeHandle Entities;
        [ReadOnly] internal ComponentTypeHandle<BodyJointBreakLimits> LimitType;
        internal float InverseTime;
        internal NativeStream.Writer Notifications;

        public unsafe void Execute(in ArchetypeChunk chunk, int unfilteredChunkIndex, bool useEnabledMask,
            in v128 chunkEnabledMask)
        {
            BodyJointBreak* breaks = (BodyJointBreak*)chunk.GetNativeArray(ref BreakType).GetUnsafePtr();
            NativeArray<BodyJointBreakLimits> limits = chunk.GetNativeArray(ref LimitType);
            NativeArray<Entity> joints = chunk.GetNativeArray(Entities);
            var enabled = chunk.GetEnabledMask(ref BreakType);
            Notifications.BeginForEachIndex(unfilteredChunkIndex);
            for (int i = 0; i < chunk.Count; i++)
            {
                if (enabled[i])
                    continue;

                ref BodyJointBreak load = ref breaks[i];
                float force = math.length(load.LinearImpulse) * InverseTime;
                float torque = math.length(load.AngularImpulse) * InverseTime;
                load.LinearImpulse = default;
                load.AngularImpulse = default;
                BodyJointBreakLimits limit = limits[i];
                if (force > limit.Force || torque > limit.Torque)
                {
                    load.Force = force;
                    load.Torque = torque;
                    chunk.SetComponentEnabled(ref BreakType, i, true);
                    Notifications.Write(new BodyJointBreakNotification { Joint = joints[i], Break = load });
                }
            }

            Notifications.EndForEachIndex();
        }
    }
}
