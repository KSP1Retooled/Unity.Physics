using System;
using System.Threading;
using Unity.Burst;
using Unity.Burst.Intrinsics;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Entities;
using Unity.Jobs;
using Unity.Mathematics;
using Unity.Physics;
using Unity.Physics.Collision.Colliders.Building;
using Unity.Physics.Store.Bodies;

namespace KSP.Retooled.Physics.Reports
{
    internal struct ContactInbox : IComponentData
    {
        internal int Gate;
    }

    [InternalBufferCapacity(2)]
    internal struct PendingBodyContact : IBufferElementData, IComparable<PendingBodyContact>
    {
        internal BodyContactEvent Contact;

        public readonly int CompareTo(PendingBodyContact other)
        {
            int result = Contact.ComparePair(in other.Contact);
            if (result != 0)
                return result;

            result = other.Contact.Impulse.CompareTo(Contact.Impulse);
            if (result != 0)
                return result;

            result = Contact.Position.x.CompareTo(other.Contact.Position.x);
            if (result != 0)
                return result;

            result = Contact.Position.y.CompareTo(other.Contact.Position.y);
            if (result != 0)
                return result;

            return Contact.Position.z.CompareTo(other.Contact.Position.z);
        }
    }

    internal unsafe struct MixedContactCapture
    {
        internal EntityQuery Receivers;
        internal bool Enabled;
        internal ComponentLookup<ContactInbox> Inboxes;
        internal BufferLookup<PendingBodyContact> Pending;
        internal BufferTypeHandle<BodyContactEvent> EventType;
        internal BufferTypeHandle<PendingBodyContact> PendingType;
        internal EntityTypeHandle Entities;
        internal NativeStream Notifications;

        internal void Schedule(ref Simulation simulation, PhysicsWorld world, BodyData* store,
            uint idOffset, bool mixed, JobHandle dependency, ref JobHandle pending)
        {
            JobHandle collected = dependency;
            if (mixed)
            {
                var singleton = new SimulationSingleton();
                singleton.InitializeFromSimulation(ref simulation);
                var capture = new Capture
                {
                    Bodies = world.Bodies,
                    Motions = world.MotionDatas,
                    Velocities = world.MotionVelocities,
                    Store = store,
                    IdOffset = idOffset,
                    Inboxes = Inboxes,
                    Pending = Pending,
                };
                JobHandle collisions = ICollisionEventJobExtensions.ScheduleParallel(capture, 1, singleton, dependency);
                pending = JobHandle.CombineDependencies(pending, collisions);
                collected = ITriggerEventJobExtensions.ScheduleParallel(capture, 1, singleton, collisions);
                pending = JobHandle.CombineDependencies(pending, collected);
            }

            JobHandle published = new Publish
            {
                EventType = EventType,
                PendingType = PendingType,
                Entities = Entities,
                Notifications = Notifications.AsWriter(),
            }.ScheduleParallel(Receivers, collected);
            pending = JobHandle.CombineDependencies(pending, published);
        }

        [BurstCompile]
        private struct Capture : ICollisionEventsJob, ITriggerEventsJob
        {
            [ReadOnly] internal NativeArray<RigidBody> Bodies;
            [ReadOnly] internal NativeArray<MotionData> Motions;
            [ReadOnly] internal NativeArray<MotionVelocity> Velocities;
            [NativeDisableUnsafePtrRestriction] internal BodyData* Store;
            internal uint IdOffset;
            [NativeDisableParallelForRestriction] internal ComponentLookup<ContactInbox> Inboxes;
            [NativeDisableParallelForRestriction] internal BufferLookup<PendingBodyContact> Pending;

            public void Execute(CollisionEvent collision)
            {
                RigidBody a = Bodies[collision.BodyIndexA];
                RigidBody b = Bodies[collision.BodyIndexB];
                if (!a.EntityOwned && !b.EntityOwned)
                    return;

                ref CollisionEventData data = ref collision.EventData.Value;
                float3 point = TouchingPoint(ref data);
                var contact = new BodyContactEvent
                {
                    Position = point,
                    Normal = collision.Normal,
                    Impulse = data.SolverImpulse,
                    RelativeVelocity = PointVelocity(collision.BodyIndexA, collision.InputVelocityA, point, collision.TimeStep)
                        - PointVelocity(collision.BodyIndexB, collision.InputVelocityB, point, collision.TimeStep),
                };
                SendBoth(a, b, collision.ColliderKeyA, collision.ColliderKeyB, contact);
            }

            /// <summary>
            /// The middle of the points that touch. When a body hits with its tip, the narrow phase also reports corners
            /// that are still far from the surface.
            /// </summary>
            private static float3 TouchingPoint(ref CollisionEventData data)
            {
                const float tolerance = 0.01f;
                float nearest = float.MaxValue;
                for (int i = 0; i < data.NumNarrowPhaseContactPoints; i++)
                {
                    nearest = math.min(nearest, data.AccessContactPoint(i).Distance);
                }

                float3 sum = float3.zero;
                int count = 0;
                for (int i = 0; i < data.NumNarrowPhaseContactPoints; i++)
                {
                    ContactPoint contact = data.AccessContactPoint(i);
                    if (contact.Distance <= math.max(nearest, 0f) + tolerance)
                    {
                        sum += contact.Position;
                        count++;
                    }
                }

                return sum / math.max(count, 1);
            }

            /// <summary>The velocity of a body at a contact, before the solver changed it.</summary>
            private float3 PointVelocity(int body, in Velocity before, float3 point, float step)
            {
                if (body >= Motions.Length)
                    return float3.zero;

                // The contact was found before the step moved the body, so take that movement back.
                RigidTransform pose = Motions[body].WorldFromMotion;
                Integrator.Integrate(ref pose, Velocities[body], -step);
                return before.Linear + math.cross(math.rotate(pose.rot, before.Angular), point - pose.pos);
            }

            public void Execute(TriggerEvent trigger)
            {
                RigidBody a = Bodies[trigger.BodyIndexA];
                RigidBody b = Bodies[trigger.BodyIndexB];
                if (!a.EntityOwned && !b.EntityOwned)
                    return;

                SendBoth(a, b, trigger.ColliderKeyA, trigger.ColliderKeyB, new BodyContactEvent { IsTrigger = true });
            }

            private void SendBoth(in RigidBody a, in RigidBody b, ColliderKey keyA, ColliderKey keyB,
                BodyContactEvent contact)
            {
                Entity entityA = Owner(in a);
                Entity entityB = Owner(in b);
                Send(entityA, entityB, in a, in b, keyA, keyB, contact);
                contact.Normal = -contact.Normal;
                contact.RelativeVelocity = -contact.RelativeVelocity;
                Send(entityB, entityA, in b, in a, keyB, keyA, contact);
            }

            private Entity Owner(in RigidBody body)
            {
                if (body.EntityOwned)
                    return body.Entity;

                return Store[body.Entity.Index].entity;
            }

            private void Send(Entity owner, Entity other, in RigidBody body, in RigidBody otherBody, ColliderKey key,
                ColliderKey otherKey, BodyContactEvent contact)
            {
                if (!Inboxes.HasComponent(owner))
                    return;

                contact.OtherBody = other;
                contact.Shape = Shape(in body, key);
                contact.OtherShape = Shape(in otherBody, otherKey);
                contact.OtherNativeCollider = NativeCollider(in otherBody, otherKey);
                contact.Collider = key;
                contact.OtherCollider = otherKey;
                ref int gate = ref Inboxes.GetRefRW(owner).ValueRW.Gate;
                while (Interlocked.CompareExchange(ref gate, 1, 0) != 0)
                {
                    Unity.Burst.Intrinsics.Common.Pause();
                }

                try
                {
                    Pending[owner].Add(new PendingBodyContact { Contact = contact });
                }
                finally
                {
                    Volatile.Write(ref gate, 0);
                }
            }

            private static Entity Shape(in RigidBody body, ColliderKey key)
            {
                if (body.EntityOwned)
                    return EntityColliderQueries.ShapeOf(in body, key);

                return Entity.Null;
            }

            private ulong NativeCollider(in RigidBody body, ColliderKey key)
            {
                if (body.EntityOwned)
                    return 0;

                BodyData* row = Store + body.Entity.Index;
                int shape = ColliderBuilder.ShapeIndexOf(body.Collider, key, ColliderBuilder.FirstSupported(row));
                if ((uint)shape >= row->shapeCount || row->shapes[shape]->userData == null)
                    return 0;

                return *(ulong*)((byte*)row->shapes[shape]->userData + IdOffset);
            }
        }

        [BurstCompile]
        private struct Publish : IJobChunk
        {
            internal BufferTypeHandle<BodyContactEvent> EventType;
            internal BufferTypeHandle<PendingBodyContact> PendingType;
            [ReadOnly] internal EntityTypeHandle Entities;
            internal NativeStream.Writer Notifications;

            public void Execute(in ArchetypeChunk chunk, int unfilteredChunkIndex, bool useEnabledMask, in v128 chunkEnabledMask)
            {
                var events = chunk.GetBufferAccessor(ref EventType);
                var incoming = chunk.GetBufferAccessor(ref PendingType);
                NativeArray<Entity> bodies = chunk.GetNativeArray(Entities);
                Notifications.BeginForEachIndex(unfilteredChunkIndex);
                for (int i = 0; i < chunk.Count; i++)
                {
                    DynamicBuffer<BodyContactEvent> output = events[i];
                    Merge(output, incoming[i]);
                    for (int index = 0; index < output.Length; index++)
                    {
                        Notifications.Write(new BodyContactNotification { Body = bodies[i], Contact = output[index] });
                    }
                }

                Notifications.EndForEachIndex();
            }

            private static void Merge(DynamicBuffer<BodyContactEvent> events, DynamicBuffer<PendingBodyContact> incoming)
            {
                if (incoming.IsEmpty && events.IsEmpty)
                    return;

                incoming.AsNativeArray().Sort();
                using var next = new NativeList<BodyContactEvent>(incoming.Length + events.Length, Allocator.Temp);
                int previous = 0;
                for (int i = 0; i < incoming.Length; i++)
                {
                    BodyContactEvent current = incoming[i].Contact;
                    if (i != 0 && current.ComparePair(in incoming.ElementAt(i - 1).Contact) == 0)
                        continue;

                    while (previous < events.Length && events[previous].ComparePair(in current) < 0)
                    {
                        AppendExit(next, events[previous++]);
                    }

                    if (previous < events.Length && events[previous].ComparePair(in current) == 0)
                    {
                        if (events[previous].Phase != BodyContactPhase.Exit)
                            current.Phase = BodyContactPhase.Stay;

                        previous++;
                    }

                    next.Add(current);
                }

                for (; previous < events.Length; previous++)
                {
                    AppendExit(next, events[previous]);
                }

                events.CopyFrom(next.AsArray());
                incoming.Clear();
            }

            private static void AppendExit(NativeList<BodyContactEvent> next, BodyContactEvent contact)
            {
                if (contact.Phase == BodyContactPhase.Exit)
                    return;

                contact.Phase = BodyContactPhase.Exit;
                contact.Impulse = 0.0f;
                next.Add(contact);
            }
        }
    }
}
