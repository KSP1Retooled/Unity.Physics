using Unity.Burst;
using Unity.Burst.Intrinsics;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Entities;
using Unity.Jobs;
using Unity.Mathematics;
using Unity.Physics.Collision.Colliders.Building;
using Unity.Physics.Collision.Queries.Collectors;
using Unity.Physics.Store.Bodies;
using Unity.Physics.Store.Shapes;
using Unity.Physics.Store.World;
using Unity.Physics.Stepping;

namespace Unity.Physics.Dynamics.Vehicles;

internal struct EntityWheelSolver
{
    internal EntityQuery Wheels;
    internal ComponentTypeHandle<EntityWheel> InputType;
    internal ComponentTypeHandle<EntityWheelState> OutputType;
    internal EntityTypeHandle Entities;
    internal UnsafeParallelHashMap<Entity, EntityWheelMount> Mounts;
    internal ComponentLookup<PhysicsVelocity> StartVelocities;
    internal AllocatorManager.AllocatorHandle Allocator;

    internal unsafe JobHandle Schedule(PhysicsWorld world, WorldData* store, uint idOffset,
        float dt, JobHandle dependency, in ModelColliderFilters filters, StoreGlobals* globals)
    {
        int count = Wheels.CalculateEntityCount();
        if (count == 0 || dt <= 0f)
            return dependency;

        var impulses = new NativeParallelMultiHashMap<int, Impulse>(3 * count, Allocator);
        JobHandle gathered = new Gather
        {
            Inputs = InputType,
            Outputs = OutputType,
            Entities = Entities,
            Mounts = Mounts,
            StartVelocities = StartVelocities,
            Collision = world.CollisionWorld,
            Motions = world.MotionDatas,
            Velocities = world.MotionVelocities,
            Impulses = impulses.AsParallelWriter(),
            Store = store->bodies,
            Globals = globals,
            Filters = filters,
            IdOffset = idOffset,
            Dt = dt,
        }.ScheduleParallel(Wheels, dependency);
        return new Apply
        {
            Impulses = impulses,
            Motions = world.MotionDatas,
            Velocities = world.MotionVelocities,
        }.Schedule(world.NumDynamicBodies, 64, gathered);
    }

    private struct Impulse
    {
        internal float3 Value;
        internal float3 Point;
    }

    [BurstCompile]
    private unsafe struct Gather : IJobChunk
    {
        [ReadOnly] internal ComponentTypeHandle<EntityWheel> Inputs;
        internal ComponentTypeHandle<EntityWheelState> Outputs;
        [ReadOnly] internal EntityTypeHandle Entities;
        internal UnsafeParallelHashMap<Entity, EntityWheelMount> Mounts;
        [ReadOnly] internal ComponentLookup<PhysicsVelocity> StartVelocities;
        [ReadOnly] internal CollisionWorld Collision;
        [ReadOnly] internal NativeArray<MotionData> Motions;
        [ReadOnly] internal NativeArray<MotionVelocity> Velocities;
        internal NativeParallelMultiHashMap<int, Impulse>.ParallelWriter Impulses;
        [NativeDisableUnsafePtrRestriction] internal BodyData* Store;
        [NativeDisableUnsafePtrRestriction] internal StoreGlobals* Globals;
        internal ModelColliderFilters Filters;
        internal uint IdOffset;
        internal float Dt;

        public void Execute(in ArchetypeChunk chunk, int index, bool useMask, in v128 mask)
        {
            NativeArray<EntityWheel> inputs = chunk.GetNativeArray(ref Inputs);
            NativeArray<EntityWheelState> outputs = chunk.GetNativeArray(ref Outputs);
            NativeArray<Entity> entities = chunk.GetNativeArray(Entities);
            var indices = new ChunkEntityEnumerator(useMask, mask, chunk.Count);
            while (indices.NextEntityIndex(out int wheel))
            {
                EntityWheel input = inputs[wheel];
                Entity entity = entities[wheel];
                var mount = new EntityWheelMount { Body = entity };
                if (Mounts.IsCreated && Mounts.TryGetValue(entity, out EntityWheelMount placement))
                    mount = placement;

                outputs[wheel] = Sample(in input, in mount, outputs[wheel]);
            }
        }

        private EntityWheelState Sample(in EntityWheel wheel, in EntityWheelMount mount, EntityWheelState previous)
        {
            var result = new EntityWheelState { Jounce = -wheel.Droop, SteerAngle = wheel.SteerAngle };
            float motorTorque = wheel.MotorTorque;
            float brakeTorque = wheel.BrakeTorque;
            if (wheel.Controls.Enabled)
            {
                EntityWheelControls controls = wheel.Controls;
                result.Throttle = Approach(previous.Throttle, controls.Throttle, controls.ThrottleResponse * Dt);
                result.Brake = Approach(previous.Brake, controls.Brake, controls.BrakeResponse * Dt);
                result.Steering = Approach(previous.Steering, controls.Steering, controls.SteeringResponse * Dt);
                result.SteerAngle = result.Steering * controls.MaximumSteerAngle;

                motorTorque = result.Throttle * controls.MaximumDriveTorque;
                if (math.abs(previous.Spin) >= controls.MaximumSpin && motorTorque * previous.Spin > 0f)
                    motorTorque = 0f;

                brakeTorque = result.Brake * controls.MaximumBrakeTorque;
                if (result.Brake >= 1f)
                    brakeTorque = controls.ParkingBrakeTorque;
            }

            float inertia = math.max(wheel.Inertia, 1e-5f);
            float spin = previous.Spin + (motorTorque - wheel.Damping * previous.Spin) * Dt / inertia;
            spin = math.sign(spin) * math.max(math.abs(spin) - math.abs(brakeTorque) * Dt / inertia, 0f);
            result.Spin = spin;
            result.Angle = math.fmod(previous.Angle + spin * Dt, 2f * math.PI);

            int chassis = Collision.GetRigidBodyIndex(mount.Body);
            if ((uint)chassis >= (uint)Motions.Length || !StartVelocities.TryGetComponent(mount.Body, out var start))
                return result;

            RigidBody body = Collision.Bodies[chassis];
            quaternion orientation = math.mul(body.WorldFromBody.rot, wheel.Orientation);
            float3 up = math.rotate(orientation, math.up());
            float3 center = math.transform(body.WorldFromBody, wheel.Center);
            float3 rayStart = center + up * (wheel.Compression + wheel.Radius);
            float length = wheel.Compression + wheel.Droop + 2f * wheel.Radius;
            var collector = new GroundHit
            {
                Bodies = Collision.Bodies,
                Store = Store,
                Globals = Globals,
                Filters = Filters,
                Vessel = mount.Vessel,
                Own = chassis,
                Direction = -up,
                Limit = 1f,
            };
            Collision.CastRay(new RaycastInput
            {
                Start = rayStart,
                End = rayStart - up * length,
                Filter = wheel.Filter,
            }, ref collector);
            if (collector.NumHits == 0)
                return result;

            RaycastHit hit = collector.Hit;
            float reach = wheel.Compression + 2f * wheel.Radius - hit.Fraction * length;
            float jounce = math.clamp(reach, -wheel.Droop, wheel.Compression);
            RigidTransform motion = Motions[chassis].WorldFromMotion;
            float3 ownAngular = math.rotate(motion.rot, start.Angular);
            float3 ownVelocity = start.Linear + math.cross(ownAngular, hit.Position - motion.pos);
            float3 contactVelocity = ownVelocity - VelocityAt(hit.RigidBodyIndex, hit.Position);
            float speed = -math.dot(contactVelocity, hit.SurfaceNormal) / math.max(math.dot(up, hit.SurfaceNormal), 0.1f);
            if (reach > wheel.Compression)
                speed = math.min(speed, (wheel.Compression - previous.Jounce) / Dt);

            float3 normal = hit.SurfaceNormal;
            float3 heading = math.rotate(math.mul(orientation, quaternion.RotateY(result.SteerAngle)), math.forward());
            float3 forward = math.normalizesafe(heading - normal * math.dot(heading, normal), heading);
            float3 side = math.cross(normal, forward);
            float along = math.dot(contactVelocity, forward);
            float across = math.dot(contactVelocity, side);
            float roll = spin * wheel.Radius;
            float load = math.max(math.max(wheel.SprungMass * wheel.Gravity + wheel.Spring * jounce, 0f)
                + wheel.Damper * speed, 0f);
            float normalImpulse = load * Dt;
            int ground = hit.RigidBodyIndex;
            float longitudinalMass = EffectiveInverseMass(chassis, hit.Position, forward)
                + EffectiveInverseMass(ground, hit.Position, forward) + wheel.Radius * wheel.Radius / inertia;
            float lateralMass = EffectiveInverseMass(chassis, hit.Position, side)
                + EffectiveInverseMass(ground, hit.Position, side);
            float2 grip = normalImpulse * math.max(new float2(wheel.LongitudinalGrip, wheel.LateralGrip), 0f);
            float2 slipImpulse = new float2(roll - along, -across)
                / math.max(new float2(longitudinalMass, lateralMass), 1e-5f);
            float2 normalized = math.select(float2.zero, slipImpulse / math.max(grip, 1e-5f), grip > 0f);
            float2 friction = grip * normalized * math.rsqrt(math.max(1f, math.lengthsq(normalized)));
            float3 traction = forward * friction.x + side * friction.y;
            float3 support = normal * normalImpulse;
            if (Velocities[chassis].InverseMass > 0f)
            {
                Impulses.Add(chassis, new Impulse
                {
                    Value = support,
                    Point = math.transform(body.WorldFromBody, wheel.ForcePoint),
                });
                if (math.any(traction != float3.zero))
                    Impulses.Add(chassis, new Impulse { Value = traction, Point = hit.Position });
            }

            if (ground < Velocities.Length && Velocities[ground].InverseMass > 0f)
                Impulses.Add(ground, new Impulse { Value = -support - traction, Point = hit.Position });

            result.Grounded = true;
            result.Point = hit.Position;
            result.Normal = normal;
            result.Forward = forward;
            result.Sideways = side;
            result.Load = load;
            result.Jounce = jounce;
            result.Spin -= friction.x * wheel.Radius / inertia;
            result.Angle = math.fmod(previous.Angle + result.Spin * Dt, 2f * math.PI);
            result.ForwardSlip = (roll - along) / math.max(math.abs(along), math.abs(roll) + 0.1f);
            result.SidewaysSlip = math.atan(across / (math.abs(along) + 1f));
            result.LocalVelocity = new float2(across, along);
            result.ContactVelocity = contactVelocity;
            IdentifyGround(Collision.Bodies[ground], hit.ColliderKey, ref result);
            return result;
        }

        private static float Approach(float value, float target, float maximumChange) =>
            value + math.clamp(target - value, -maximumChange, maximumChange);

        private void IdentifyGround(in RigidBody ground, ColliderKey key, ref EntityWheelState state)
        {
            if (ground.EntityOwned)
            {
                Entity shape = EntityColliderQueries.ShapeOf(in ground, key);
                if (Filters.Shapes.IsCreated && Filters.Shapes.TryGetValue(shape, out var binding))
                    state.NativeCollider = binding.NativeId;

                return;
            }

            BodyData* row = Store + ground.Entity.Index;
            int shapeIndex = ColliderBuilder.ShapeIndexOf(ground.Collider, key, ColliderBuilder.FirstSupported(row));
            void* data = row->shapes[shapeIndex]->userData;
            if (data != null)
                state.NativeCollider = *(ulong*)((byte*)data + IdOffset);
        }

        private float3 VelocityAt(int index, float3 point)
        {
            if (index >= Velocities.Length)
                return float3.zero;

            RigidTransform pose = Motions[index].WorldFromMotion;
            MotionVelocity velocity = Velocities[index];
            return velocity.LinearVelocity + math.cross(math.rotate(pose.rot, velocity.AngularVelocity), point - pose.pos);
        }

        private float EffectiveInverseMass(int index, float3 point, float3 direction)
        {
            if (index >= Velocities.Length)
                return 0f;

            RigidTransform pose = Motions[index].WorldFromMotion;
            MotionVelocity velocity = Velocities[index];
            float3 axis = math.rotate(math.conjugate(pose.rot), math.cross(point - pose.pos, direction));
            return velocity.InverseMass + math.dot(axis * axis, velocity.InverseInertia);
        }
    }

    private unsafe struct GroundHit : ICollector<RaycastHit>
    {
        internal NativeArray<RigidBody> Bodies;
        internal BodyData* Store;
        internal StoreGlobals* Globals;
        internal ModelColliderFilters Filters;
        internal Entity Vessel;
        internal int Own;
        internal float3 Direction;
        internal RaycastHit Hit;
        internal float Limit;

        public bool EarlyOutOnFirstHit => false;
        public float MaxFraction => Limit;
        public int NumHits { get; private set; }

        public bool AddHit(RaycastHit hit)
        {
            if (hit.RigidBodyIndex == Own || hit.Material.CollisionResponse == CollisionResponsePolicy.RaiseTriggerEvents)
                return false;

            RigidBody body = Bodies[hit.RigidBodyIndex];
            if (!body.EntityOwned)
            {
                if (body.Entity.Version == 0)
                    return false;

                BodyData* row = Store + body.Entity.Index;
                int shapeIndex = ColliderBuilder.ShapeIndexOf(body.Collider, hit.ColliderKey,
                    ColliderBuilder.FirstSupported(row));
                ShapeData* shape = row->shapes[shapeIndex];
                if ((shape->flags & StoreConstants.ShapeFlagSceneQuery) == 0 || shape->collisionDisabled != 0)
                    return false;

                if (Filters.Proxies.IsCreated && Filters.IsProxy(Globals, shape))
                    return false;
            }
            else if (Vessel != Entity.Null && Filters.Shapes.IsCreated)
            {
                Entity leaf = EntityColliderQueries.ShapeOf(in body, hit.ColliderKey);
                if (Filters.Shapes.TryGetValue(leaf, out ModelColliderEntry entry) && entry.Group.Vessel == Vessel)
                    return false;
            }

            if (body.EntityOwned && Filters.Shapes.IsCreated && Filters.IsInactive(Globals, in body, hit.ColliderKey))
                return false;

            if (QueryCollectors.IsBackface((Collider*)body.Collider.GetUnsafePtr(), hit.ColliderKey, body.WorldFromBody,
                Direction))
            {
                return false;
            }

            if (NumHits != 0)
            {
                if (hit.Fraction > Hit.Fraction)
                    return false;

                if (hit.Fraction == Hit.Fraction && hit.Entity.CompareTo(Hit.Entity) >= 0)
                    return false;
            }

            Limit = QueryCollectors.JustAbove(hit.Fraction);
            Hit = hit;
            NumHits = 1;
            return true;
        }
    }

    [BurstCompile]
    private struct Apply : IJobParallelFor
    {
        [ReadOnly] internal NativeParallelMultiHashMap<int, Impulse> Impulses;
        [ReadOnly] internal NativeArray<MotionData> Motions;
        internal NativeArray<MotionVelocity> Velocities;

        public void Execute(int index)
        {
            if (!Impulses.TryGetFirstValue(index, out Impulse impulse, out var iterator))
                return;

            RigidTransform pose = Motions[index].WorldFromMotion;
            double3 linear = default;
            double3 angular = default;
            do
            {
                linear += (double3)impulse.Value;
                angular += (double3)math.cross(impulse.Point - pose.pos, impulse.Value);
            }
            while (Impulses.TryGetNextValue(out impulse, ref iterator));

            MotionVelocity velocity = Velocities[index];
            velocity.LinearVelocity += (float3)linear * velocity.InverseMass;
            velocity.AngularVelocity += math.rotate(math.conjugate(pose.rot), (float3)angular) * velocity.InverseInertia;
            Velocities[index] = velocity;
        }
    }
}
