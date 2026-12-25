using NUnit.Framework;
using KSP.Retooled.Physics.Entities;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Entities;
using Unity.Mathematics;
using Unity.Physics;
using Unity.Transforms;
using UnityEditor.SceneManagement;
using UnityEngine.SceneManagement;
using PhysicsScene = KSP.Retooled.Physics.Tests.Scenes.PhysicsScene;

namespace KSP.Retooled.Physics.Tests.Host;

public sealed class HybridEntityPhysicsTests : PhysicsScene
{
    private static EntityManager Manager => BodyEntityWorld.World.EntityManager;

    [SetUp]
    public void RequireRetooledPhysics()
    {
        Assume.That(BackendInfo.IsRetooled, "needs --backend retooled");
    }

    [Test]
    public void ADefaultEntityBodyDoesNotAdvanceInAnIsolatedScene()
    {
        Scene preview = EditorSceneManager.NewPreviewScene();
        float3 start = new(30f, 4f, 0f);
        Entity body = CreateBody(start);
        try
        {
            UnityEngine.PhysicsScene isolated = UnityEngine.PhysicsSceneExtensions.GetPhysicsScene(preview);
            Assert.That(isolated, Is.Not.EqualTo(UnityEngine.Physics.defaultPhysicsScene));
            var previewObject = new UnityEngine.GameObject("Preview body");
            SceneManager.MoveGameObjectToScene(previewObject, preview);
            var previewBody = previewObject.AddComponent<UnityEngine.Rigidbody>();
            previewBody.useGravity = false;
            previewBody.linearVelocity = UnityEngine.Vector3.right;
            Manager.SetComponentData(body, new PhysicsVelocity { Linear = new float3(4f, 0f, 0f) });

            isolated.Simulate(Step);
            Assert.That(previewBody.position.x, Is.GreaterThan(0f));
            Assert.That(Manager.GetComponentData<LocalTransform>(body).Position, Is.EqualTo(start));

            Simulate();
            Assert.That(Manager.GetComponentData<LocalTransform>(body).Position.x, Is.GreaterThan(start.x));
        }
        finally
        {
            Manager.DestroyEntity(body);
            EditorSceneManager.ClosePreviewScene(preview);
            Simulate();
        }
    }

    [TestCase(0)]
    [TestCase(80)]
    public void EntityBodyRestsOnNativeGround(int extraNativeStatics)
    {
        Ground();
        for (int i = 0; i < extraNativeStatics; i++)
        {
            Box(new UnityEngine.Vector3(20.0f + 2.0f * i, -0.5f, 0.0f), UnityEngine.Vector3.one);
        }

        using var box = BoxCollider.Create(new BoxGeometry
        {
            Orientation = quaternion.identity,
            Size = new float3(1.0f),
        });
        Entity body = CreateBody(new float3(0.0f, 3.0f, 0.0f));
        try
        {
            Manager.AddComponentData(body, new PhysicsCollider { Value = box });
            Manager.SetComponentData(body, PhysicsMass.CreateDynamic(box.Value.MassProperties, 1.0f));
            Manager.SetComponentData(body, new PhysicsGravityFactor { Value = 1.0f });

            Simulate(120);
            LocalTransform pose = Manager.GetComponentData<LocalTransform>(body);
            PhysicsVelocity motion = Manager.GetComponentData<PhysicsVelocity>(body);
            Assert.That(pose.Position.y, Is.EqualTo(0.5f).Within(0.04f));
            Assert.That(math.length(motion.Linear), Is.LessThan(0.1f));

            PhysicsWorld world = SolvedWorld();
            var ray = new RaycastInput
            {
                Start = new float3(0.0f, 3.0f, 0.0f),
                End = new float3(0.0f, -1.0f, 0.0f),
                Filter = CollisionFilter.Default,
            };
            Assert.That(world.CollisionWorld.CastRay(ray, out RaycastHit hit), Is.True);
            Assert.That(hit.Entity, Is.EqualTo(body));
            Assert.That(hit.RigidBodyIndex, Is.EqualTo(world.GetRigidBodyIndex(body)));
            Assert.That(UnityEngine.Physics.Raycast(UnityEngine.Vector3.up * 3.0f, UnityEngine.Vector3.down,
                out UnityEngine.RaycastHit nativeHit, 4.0f), Is.True);
            Assert.That(nativeHit.point.y, Is.EqualTo(0.0f).Within(0.01f));
        }
        finally
        {
            Manager.DestroyEntity(body);
            Simulate();
        }
    }

    [Test]
    public void PartQueriesResolveShapeEntitiesInsideCompoundBodies()
    {
        Ground();
        var nativeBox = Box(new UnityEngine.Vector3(50f, 1f, 0f), UnityEngine.Vector3.one);
        const uint partLayer = 1u << 12;
        const uint triggerLayer = 1u << 13;
        var geometry = new BoxGeometry { Size = new float3(1f), Orientation = quaternion.identity };
        using var solid = BoxCollider.Create(geometry, new CollisionFilter
        {
            BelongsTo = partLayer,
            CollidesWith = uint.MaxValue,
        });
        Material triggerMaterial = Material.Default;
        triggerMaterial.CollisionResponse = CollisionResponsePolicy.RaiseTriggerEvents;
        using var trigger = BoxCollider.Create(geometry, new CollisionFilter
        {
            BelongsTo = triggerLayer,
            CollidesWith = uint.MaxValue,
        }, triggerMaterial);
        Entity body = CreateBody(new float3(0f, 3f, 0f));
        Entity solidShape = Manager.CreateEntity();
        Entity triggerShape = Manager.CreateEntity();
        using var children = new NativeArray<CompoundCollider.ColliderBlobInstance>(new[]
        {
            new CompoundCollider.ColliderBlobInstance
            {
                Collider = solid,
                CompoundFromChild = RigidTransform.identity,
                Entity = solidShape,
            },
            new CompoundCollider.ColliderBlobInstance
            {
                Collider = trigger,
                CompoundFromChild = new RigidTransform(quaternion.identity, new float3(0f, 2f, 0f)),
                Entity = triggerShape,
            },
        }, Allocator.Temp);
        using var compound = CompoundCollider.Create(children);
        try
        {
            Manager.AddComponentData(body, new PhysicsCollider { Value = compound });
            Simulate();
            nativeBox.transform.position += UnityEngine.Vector3.right * 5f;
            UnityEngine.Physics.SyncTransforms();
            Assert.That(UnityEngine.Physics.Raycast(new UnityEngine.Vector3(50f, 3f, 0f), UnityEngine.Vector3.down,
                5f), Is.False);
            using EntityQuery query = Manager.CreateEntityQuery(ComponentType.ReadOnly<EntityColliderWorld>());
            EntityColliderWorld publication = query.GetSingleton<EntityColliderWorld>();
            Assert.That(publication.TryGetSnapshot(Manager, out PhysicsWorldSingleton world), Is.True);
            var start = new double3(0d, 7d, 0d);
            var end = new double3(0d, -1d, 0d);
            Assert.That(EntityColliderQueries.CastRay(in world, start, end, partLayer | triggerLayer,
                QueryInteraction.Default, Entity.Null, out EntityColliderHit closest), Is.True);
            Assert.That(closest.Shape, Is.EqualTo(triggerShape));
            Assert.That(EntityColliderQueries.CastRay(in world, start, end, partLayer | triggerLayer,
                QueryInteraction.IgnoreTriggers, Entity.Null, out EntityColliderHit withoutTriggers), Is.True);
            Assert.That(withoutTriggers.Body, Is.EqualTo(body));
            Assert.That(withoutTriggers.Shape, Is.EqualTo(solidShape));
            Assert.That(withoutTriggers.Position.y, Is.EqualTo(3.5d).Within(0.02d));
            Assert.That(EntityColliderQueries.CastRay(in world, start, end, partLayer,
                QueryInteraction.Default, body, out _), Is.False);

            var overlaps = new NativeList<EntityColliderHit>(Allocator.Temp);
            try
            {
                Assert.That(EntityColliderQueries.OverlapSphere(in world, new double3(0d, 4d, 0d), 1f,
                    partLayer | triggerLayer, QueryInteraction.Default, Entity.Null, ref overlaps), Is.True);
                Assert.That(overlaps.Length, Is.EqualTo(2));
                for (int index = 0; index < overlaps.Length; index++)
                {
                    Assert.That(overlaps[index].Body, Is.EqualTo(body));
                }
            }
            finally
            {
                overlaps.Dispose();
            }

            Manager.DestroyEntity(solidShape);
            Assert.That(publication.TryGetSnapshot(Manager, out _), Is.False);
        }
        finally
        {
            Manager.DestroyEntity(body);
            if (Manager.Exists(solidShape))
            {
                Manager.DestroyEntity(solidShape);
            }

            Manager.DestroyEntity(triggerShape);
            Simulate();
        }
    }

    [Test]
    public void EntityWheelsShareAChassisAndPushTheirGroundBody()
    {
        Box(new UnityEngine.Vector3(0f, -10f, 0f), new UnityEngine.Vector3(20f, 1f, 20f));
        Entity chassis = CreateBody(new float3(0f, 0.8f, 0f));
        Entity platform = CreateBody(new float3(0f, -0.5f, 0f));
        using var geometry = BoxCollider.Create(new BoxGeometry
        {
            Size = new float3(8f, 1f, 8f),
            Orientation = quaternion.identity,
        });
        Entity left = Manager.CreateEntity(typeof(EntityWheel), typeof(EntityWheelState), typeof(PhysicsWorldIndex));
        Entity right = Manager.CreateEntity(typeof(EntityWheel), typeof(EntityWheelState), typeof(PhysicsWorldIndex));
        using var mounts = new UnsafeParallelHashMap<Entity, EntityWheelMount>(2, Allocator.TempJob);
        try
        {
            Manager.AddComponentData(platform, new PhysicsCollider { Value = geometry });
            var wheel = new EntityWheel
            {
                Filter = CollisionFilter.Default,
                Center = new float3(-0.5f, 0f, 0f),
                Orientation = quaternion.identity,
                Radius = 0.5f,
                Compression = 0.25f,
                Droop = 0.5f,
                SprungMass = 2f,
                Gravity = 10f,
                Spring = 20f,
                Inertia = 1f,
                MotorTorque = 3f,
                LongitudinalGrip = 1f,
                LateralGrip = 1f,
            };
            Manager.SetComponentData(left, wheel);
            wheel.Center.x = 0.5f;
            Manager.SetComponentData(right, wheel);
            mounts.Add(left, new EntityWheelMount { Body = chassis });
            mounts.Add(right, new EntityWheelMount { Body = chassis });
            SetColliderGroups(new ModelColliderStepGroups { Wheels = mounts });
            Entity changed = Manager.CreateEntity();
            Manager.DestroyEntity(changed);
            Simulate();
            Assert.That(Manager.GetComponentData<EntityWheelState>(left).Grounded, Is.False);

            SetColliderGroups(new ModelColliderStepGroups { Wheels = mounts });

            Simulate();
            EntityWheelState leftHit = Manager.GetComponentData<EntityWheelState>(left);
            EntityWheelState rightHit = Manager.GetComponentData<EntityWheelState>(right);
            Assert.That(leftHit.Grounded && rightHit.Grounded, Is.True);
            Assert.That(leftHit.Load, Is.EqualTo(14f).Within(0.01f));
            Assert.That(leftHit.Spin, Is.GreaterThan(0f));
            float3 chassisSpeed = Manager.GetComponentData<PhysicsVelocity>(chassis).Linear;
            float3 platformSpeed = Manager.GetComponentData<PhysicsVelocity>(platform).Linear;
            Assert.That(chassisSpeed.y, Is.GreaterThan(0f));
            Assert.That(chassisSpeed.z, Is.GreaterThan(0f));
            Assert.That(math.length(chassisSpeed + platformSpeed), Is.LessThan(0.001f));
        }
        finally
        {
            Manager.DestroyEntity(left);
            Manager.DestroyEntity(right);
            Manager.DestroyEntity(chassis);
            Manager.DestroyEntity(platform);
            Simulate();
        }
    }

    [TestCase(0f)]
    [TestCase(90f)]
    public void ABrakedEntityVehicleHoldsStillOnASlope(float headingDegrees)
    {
        float3 drift = DriveOnSlope(10f, headingDegrees, float3.zero, 100, out float3 groundVelocity);

        Assert.That(math.length(drift), Is.LessThan(0.01f), $"moved {drift} m in 2 s, velocity {groundVelocity}");
    }

    [Test]
    public void EntityWheelsStopASidewaysSlideWithoutReversingIt()
    {
        DriveOnSlope(0f, 0f, new float3(0.05f, 0f, 0f), 1, out float3 groundVelocity);

        Assert.That(groundVelocity.x, Is.EqualTo(0f).Within(0.005f), "sideways speed in m/s, one step after 0.05 m/s");
    }

    /// <summary>
    /// Lets a braked vehicle with four wheels settle on a slope, adds a velocity, and returns how far it then moves.
    /// The ground velocity is that of the vehicle where it meets the ground, because the chassis itself also rolls.
    /// </summary>
    private float3 DriveOnSlope(float slopeDegrees, float headingDegrees, float3 push, int steps, out float3 groundVelocity)
    {
        quaternion slope = quaternion.RotateX(math.radians(slopeDegrees));
        float3 normal = math.rotate(slope, math.up());
        quaternion pose = math.mul(slope, quaternion.RotateY(math.radians(headingDegrees)));
        UnityEngine.GameObject ground = Box(-0.5f * normal, new UnityEngine.Vector3(40f, 1f, 40f));
        ground.transform.rotation = slope;
        Entity chassis = CreateBody(normal * 0.75f);
        Manager.SetComponentData(chassis, LocalTransform.FromPositionRotation(normal * 0.75f, pose));
        var size = new float3(1.5f, 0.5f, 3f);
        using var shape = BoxCollider.Create(new BoxGeometry { Orientation = quaternion.identity, Size = size });
        Manager.SetComponentData(chassis, PhysicsMass.CreateDynamic(shape.Value.MassProperties, 1000f));
        Manager.SetComponentData(chassis, new PhysicsGravityFactor { Value = 1f });
        using var mounts = new UnsafeParallelHashMap<Entity, EntityWheelMount>(4, Allocator.TempJob);
        using var wheels = new NativeList<Entity>(4, Allocator.Temp);
        try
        {
            for (int i = 0; i < 4; i++)
            {
                float3 center = new float3(i % 2 == 0 ? -0.75f : 0.75f, -0.25f, i < 2 ? -1.25f : 1.25f);
                Entity wheel = Manager.CreateEntity(typeof(EntityWheel), typeof(EntityWheelState), typeof(PhysicsWorldIndex));
                Manager.SetComponentData(wheel, new EntityWheel
                {
                    Filter = CollisionFilter.Default,
                    Center = center,
                    ForcePoint = center,
                    Orientation = quaternion.identity,
                    Radius = 0.5f,
                    Compression = 0.2f,
                    Droop = 0.2f,
                    SprungMass = 250f,
                    Gravity = -Gravity * math.cos(math.radians(slopeDegrees)),
                    Spring = 20000f,
                    Damper = 2000f,
                    Inertia = 10f,
                    BrakeTorque = 5000f,
                    LongitudinalGrip = 1f,
                    LateralGrip = 1f,
                });
                wheels.Add(wheel);
                mounts.Add(wheel, new EntityWheelMount { Body = chassis });
            }

            void Step(int count)
            {
                for (int i = 0; i < count; i++)
                {
                    SetColliderGroups(new ModelColliderStepGroups { Wheels = mounts });
                    Simulate();
                }
            }

            Step(100);
            foreach (Entity wheel in wheels)
            {
                Assert.That(Manager.GetComponentData<EntityWheelState>(wheel).Grounded, Is.True);
            }

            float3 start = Manager.GetComponentData<LocalTransform>(chassis).Position;
            PhysicsVelocity settled = Manager.GetComponentData<PhysicsVelocity>(chassis);
            settled.Linear += push;
            Manager.SetComponentData(chassis, settled);
            Step(steps);
            PhysicsVelocity velocity = Manager.GetComponentData<PhysicsVelocity>(chassis);
            LocalTransform transform = Manager.GetComponentData<LocalTransform>(chassis);
            quaternion inertiaRotation = Manager.GetComponentData<PhysicsMass>(chassis).InertiaOrientation;
            float3 angular = math.rotate(math.mul(transform.Rotation, inertiaRotation), velocity.Angular);
            float height = math.dot(transform.Position, normal);
            groundVelocity = velocity.Linear + math.cross(angular, -height * normal);
            return transform.Position - start;
        }
        finally
        {
            foreach (Entity wheel in wheels)
            {
                Manager.DestroyEntity(wheel);
            }

            Manager.DestroyEntity(chassis);
            Simulate();
        }
    }

    [Test]
    public void PositionDriveRetargetsAnEntityJoint()
    {
        Ground();
        Entity chassis = CreateBody(new float3(30f, 2f, 0f));
        Entity carriage = CreateBody(new float3(32f, 2f, 0f));
        Entity joint = Manager.CreateEntity(typeof(PhysicsWorldIndex), typeof(PhysicsConstrainedBodyPair),
            typeof(PhysicsJoint), typeof(EntityJointDrive));
        try
        {
            var pivot = new BodyFrame(new RigidTransform(quaternion.identity, new float3(2f, 0f, 0f)));
            Manager.SetComponentData(joint, new PhysicsConstrainedBodyPair(chassis, carriage, enableCollision: false));
            Manager.SetComponentData(joint, PhysicsJoint.CreateFixed(pivot, BodyFrame.Identity));
            var drive = new EntityJointDrive
            {
                Mode = EntityJointDriveMode.Position,
                Target = 0.5f,
                MaximumForce = 100f,
                Frequency = 5f,
                DampingRatio = 1f,
            };
            Manager.SetComponentData(joint, drive);

            Simulate(40);
            Assert.That(Manager.GetComponentData<PhysicsJoint>(joint).JointType, Is.EqualTo(JointType.PositionalMotor));
            float forward = Manager.GetComponentData<LocalTransform>(carriage).Position.x
                - Manager.GetComponentData<LocalTransform>(chassis).Position.x - 2f;
            Assert.That(math.abs(forward), Is.EqualTo(0.5f).Within(0.05f));

            drive.Target = -0.5f;
            Manager.SetComponentData(joint, drive);
            Simulate(40);
            float reverse = Manager.GetComponentData<LocalTransform>(carriage).Position.x
                - Manager.GetComponentData<LocalTransform>(chassis).Position.x - 2f;
            Assert.That(reverse, Is.EqualTo(-forward).Within(0.05f));
        }
        finally
        {
            Manager.DestroyEntity(joint);
            Manager.DestroyEntity(chassis);
            Manager.DestroyEntity(carriage);
            Simulate();
        }
    }

    [TestCase(EntityJointDriveMode.Position)]
    [TestCase(EntityJointDriveMode.Rotation)]
    [TestCase(EntityJointDriveMode.AngularVelocity)]
    public void ADisabledDriveStopsPushing(EntityJointDriveMode mode)
    {
        Ground();
        Entity chassis = CreateBody(new float3(30f, 2f, 0f));
        Entity carriage = CreateBody(new float3(30f, 2f, 0f));
        Entity motor = Manager.CreateEntity(typeof(PhysicsWorldIndex), typeof(PhysicsConstrainedBodyPair),
            typeof(PhysicsJoint), typeof(EntityJointDrive));
        try
        {
            Manager.SetComponentData(motor, new PhysicsConstrainedBodyPair(carriage, chassis, enableCollision: false));
            Manager.SetComponentData(motor, PhysicsJoint.CreateFixed(BodyFrame.Identity, BodyFrame.Identity));
            Manager.SetComponentData(motor, new EntityJointDrive
            {
                Mode = mode,
                Target = 0.8f,
                MaximumForce = 8f,
                Frequency = 5f,
                DampingRatio = 1f
            });
            Simulate(3);
            Assert.That(Speed(), Is.GreaterThan(0.05f), "the drive pushes while it is enabled");

            Manager.SetComponentEnabled<EntityJointDrive>(motor, false);
            Manager.SetComponentData(chassis, default(PhysicsVelocity));
            Manager.SetComponentData(carriage, default(PhysicsVelocity));
            Simulate(10);
            Assert.That(Speed(), Is.LessThan(0.001f), "the drive pushes after it is disabled");

            Manager.SetComponentEnabled<EntityJointDrive>(motor, true);
            Simulate(3);
            Assert.That(Speed(), Is.GreaterThan(0.05f), "the drive pushes again");
        }
        finally
        {
            Manager.DestroyEntity(motor);
            Manager.DestroyEntity(carriage);
            Manager.DestroyEntity(chassis);
            Simulate();
        }

        float Speed()
        {
            PhysicsVelocity velocity = Manager.GetComponentData<PhysicsVelocity>(carriage);
            return math.length(velocity.Linear) + math.length(velocity.Angular);
        }
    }

    [TestCase(false)]
    [TestCase(true)]
    public void ServoTravelStopHoldsAgainstTheMotor(bool rotation)
    {
        Ground();
        Entity chassis = CreateBody(new float3(30f, 2f, 0f));
        Entity carriage = CreateBody(new float3(30f, 2f, 0f));
        Entity motor = Manager.CreateEntity(typeof(PhysicsWorldIndex), typeof(PhysicsConstrainedBodyPair),
            typeof(PhysicsJoint), typeof(EntityJointDrive));
        Entity limit = Manager.CreateEntity(typeof(PhysicsWorldIndex), typeof(PhysicsConstrainedBodyPair),
            typeof(PhysicsJoint));
        try
        {
            var pair = new PhysicsConstrainedBodyPair(carriage, chassis, enableCollision: false);
            var travel = new Unity.Physics.Math.FloatRange(-0.25f, 0.25f);
            EntityJointDriveMode mode = EntityJointDriveMode.Position;
            PhysicsJoint travelStop = PhysicsJoint.CreateLinearTravelLimit(BodyFrame.Identity, BodyFrame.Identity, travel);
            if (rotation)
            {
                mode = EntityJointDriveMode.Rotation;
                travelStop = PhysicsJoint.CreateAngularTravelLimit(BodyFrame.Identity, BodyFrame.Identity, travel);
            }

            Manager.SetComponentData(motor, pair);
            Manager.SetComponentData(motor, PhysicsJoint.CreateFixed(BodyFrame.Identity, BodyFrame.Identity));
            Manager.SetComponentData(limit, pair);
            Manager.SetComponentData(limit, travelStop);
            Manager.SetComponentData(motor, new EntityJointDrive
            {
                Mode = mode,
                Target = 0.8f,
                MaximumForce = 8f,
                Frequency = 5f,
                DampingRatio = 1f
            });

            Simulate(80);
            LocalTransform first = Manager.GetComponentData<LocalTransform>(chassis);
            LocalTransform second = Manager.GetComponentData<LocalTransform>(carriage);
            float displacement = math.abs(second.Position.x - first.Position.x);
            if (rotation)
            {
                quaternion relative = math.mul(math.inverse(first.Rotation), second.Rotation);
                displacement = 2f * math.atan2(math.abs(relative.value.x), math.abs(relative.value.w));
            }

            Assert.That(displacement, Is.EqualTo(travel.Max).Within(0.06f));
        }
        finally
        {
            Manager.DestroyEntity(limit);
            Manager.DestroyEntity(motor);
            Manager.DestroyEntity(carriage);
            Manager.DestroyEntity(chassis);
            Simulate();
        }
    }

    [Test]
    public void ModelCompoundsKeepVesselAndExplicitColliderIgnores()
    {
        var firstPosition = new float3(0f, 3f, 0f);
        var secondPosition = new float3(0.75f, 3f, 0f);
        var firstSource = WeightlessBox(firstPosition).GetComponent<UnityEngine.BoxCollider>();
        var secondSource = Box(secondPosition, UnityEngine.Vector3.one).GetComponent<UnityEngine.BoxCollider>();
        ulong firstId = UnityEngine.EntityId.ToULong(firstSource.GetEntityId());
        ulong secondId = UnityEngine.EntityId.ToULong(secondSource.GetEntityId());
        Entity first = CreateBody(firstPosition);
        Entity second = CreateBody(secondPosition);
        Entity firstLeaf = Manager.CreateEntity(typeof(ModelColliderBinding));
        Entity secondLeaf = Manager.CreateEntity(typeof(ModelColliderBinding));
        Entity vessel = Manager.CreateEntity();
        using var sources = new NativeArray<ModelColliderSource>(new[]
        {
            new ModelColliderSource { ColliderId = firstId, Leaf = firstLeaf },
            new ModelColliderSource { ColliderId = secondId, Leaf = secondLeaf },
        }, Allocator.TempJob);
        using var ranges = new NativeArray<ModelColliderRange>(new[]
        {
            new ModelColliderRange { Count = 1, WorldFromBody = new RigidTransform(quaternion.identity, firstPosition) },
            new ModelColliderRange { Start = 1, Count = 1, WorldFromBody = new RigidTransform(quaternion.identity, secondPosition) },
        }, Allocator.TempJob);
        using var baked = new NativeArray<ModelColliderBake>(2, Allocator.TempJob);
        using var groups = new UnsafeParallelHashMap<Entity, ModelColliderGroup>(2, Allocator.TempJob);
        var firstBinding = new ModelColliderBinding
        {
            NativeId = firstId,
            NativeQueryProxy = true,
        };
        var secondBinding = new ModelColliderBinding
        {
            NativeId = secondId,
            NativeQueryProxy = true,
        };
        try
        {
            UnityEngine.Physics.SyncTransforms();
            ModelColliderBaker.Schedule(sources, ranges, baked).Complete();
            Assert.That(baked[0].Success && baked[1].Success, Is.True);
            Manager.AddComponentData(first, new PhysicsCollider { Value = baked[0].Collider });
            Manager.AddComponentData(second, new PhysicsCollider { Value = baked[1].Collider });
            Manager.SetComponentData(firstLeaf, firstBinding);
            Manager.SetComponentData(secondLeaf, secondBinding);
            groups.Add(firstLeaf, new ModelColliderGroup { Vessel = vessel, Part = first });
            groups.Add(secondLeaf, new ModelColliderGroup { Vessel = vessel, Part = second });

            SetColliderGroups(new ModelColliderStepGroups { Leaves = groups });
            Simulate();
            Assert.That(Manager.GetComponentData<LocalTransform>(first).Position.x, Is.EqualTo(firstPosition.x).Within(0.001f));

            UnityEngine.Physics.IgnoreCollision(firstSource, secondSource, true);
            Assert.That(UnityEngine.Physics.GetIgnoreCollision(firstSource, secondSource), Is.True);
            groups.Remove(secondLeaf);
            SetColliderGroups(new ModelColliderStepGroups { Leaves = groups });
            Simulate();
            Assert.That(Manager.GetComponentData<LocalTransform>(first).Position.x, Is.EqualTo(firstPosition.x).Within(0.001f));

            UnityEngine.Physics.IgnoreCollision(firstSource, secondSource, false);
            firstSource.enabled = false;
            UnityEngine.Physics.SyncTransforms();
            Simulate();
            Assert.That(Manager.GetComponentData<LocalTransform>(first).Position.x, Is.EqualTo(firstPosition.x).Within(0.001f));

            firstSource.enabled = true;
            UnityEngine.Physics.SyncTransforms();
            Simulate();
            Assert.That(Manager.GetComponentData<LocalTransform>(first).Position.x, Is.LessThan(firstPosition.x - 0.01f));
        }
        finally
        {
            Manager.DestroyEntity(first);
            Manager.DestroyEntity(second);
            Manager.DestroyEntity(firstLeaf);
            Manager.DestroyEntity(secondLeaf);
            Manager.DestroyEntity(vessel);
            Simulate();
            for (int index = 0; index < baked.Length; index++)
            {
                if (baked[index].Collider.IsCreated)
                    baked[index].Collider.Dispose();
            }
        }
    }

    private static void SetColliderGroups(ModelColliderStepGroups groups)
    {
        groups.EntityOrderVersion = Manager.EntityOrderVersion;
        using EntityQuery query = Manager.CreateEntityQuery(ComponentType.ReadWrite<ModelColliderStepGroups>());
        query.SetSingleton(groups);
    }

    [Test]
    public void FixedJointTransfersAnImpulseBetweenEntityBodies()
    {
        Ground();
        Entity a = CreateBody(new float3(30.0f, 0.0f, 0.0f));
        Entity b = CreateBody(new float3(32.0f, 0.0f, 0.0f));
        Entity link = Manager.CreateEntity(typeof(PhysicsWorldIndex), typeof(PhysicsConstrainedBodyPair),
            typeof(PhysicsJoint));
        try
        {
            var pair = new PhysicsConstrainedBodyPair(a, b, enableCollision: false);
            var anchor = new BodyFrame(new RigidTransform(quaternion.identity, new float3(2.0f, 0.0f, 0.0f)));
            var fixedJoint = PhysicsJoint.CreateFixed(anchor, BodyFrame.Identity);
            fixedJoint.SetImpulseEventThresholdAllConstraints(new float3(0.1f));
            Manager.SetComponentData(link, pair);
            Manager.SetComponentData(link, fixedJoint);
            var forces = new BodyForces();
            forces.AddForce(new float3(4.0f, 0.0f, 0.0f), UnityEngine.ForceMode.Impulse);
            Manager.AddComponentData(a, forces);

            Simulate(20);

            PhysicsWorld world = SolvedWorld();
            int jointIndex = world.GetJointIndex(link);
            Assert.That(jointIndex, Is.GreaterThanOrEqualTo(0));
            Unity.Physics.Joint joint = world.Joints[jointIndex];
            Assert.That(joint.BodyPair.BodyIndexA, Is.EqualTo(world.GetRigidBodyIndex(a)));
            Assert.That(joint.BodyPair.BodyIndexB, Is.EqualTo(world.GetRigidBodyIndex(b)));

            LocalTransform poseA = Manager.GetComponentData<LocalTransform>(a);
            LocalTransform poseB = Manager.GetComponentData<LocalTransform>(b);
            PhysicsVelocity motionA = Manager.GetComponentData<PhysicsVelocity>(a);
            PhysicsVelocity motionB = Manager.GetComponentData<PhysicsVelocity>(b);
            Assert.That(poseB.Position.x - poseA.Position.x, Is.EqualTo(2.0f).Within(0.01f));
            Assert.That(motionA.Linear.x, Is.EqualTo(2.0f).Within(0.05f));
            Assert.That(motionB.Linear.x, Is.EqualTo(2.0f).Within(0.05f));
            Assert.That(Manager.GetComponentData<BodyForces>(a).Impulse, Is.EqualTo(float3.zero));

            Manager.DestroyEntity(b);
            Simulate();
            world = SolvedWorld();
            Assert.That(world.GetRigidBodyIndex(b), Is.EqualTo(-1));
            Assert.That(world.Joints[world.GetJointIndex(link)].BodyPair, Is.EqualTo(BodyIndexPair.Invalid));
        }
        finally
        {
            Manager.DestroyEntity(link);
            Manager.DestroyEntity(a);
            if (Manager.Exists(b))
            {
                Manager.DestroyEntity(b);
            }

            Simulate();
        }
    }

    [Test]
    public void ANativeBodySleepsUnderARestingEntityBody()
    {
        Ground();
        UnityEngine.Rigidbody native = DynamicBox(new UnityEngine.Vector3(0f, 0.5f, 0f));
        using var box = BoxCollider.Create(new BoxGeometry { Orientation = quaternion.identity, Size = new float3(1f) });
        Entity body = CreateBody(new float3(0f, 1.5f, 0f));
        try
        {
            Manager.AddComponentData(body, new PhysicsCollider { Value = box });
            Manager.SetComponentData(body, PhysicsMass.CreateDynamic(box.Value.MassProperties, 1f));
            Manager.SetComponentData(body, new PhysicsGravityFactor { Value = 1f });
            Simulate(100);

            for (int i = 0; i < 50; i++)
            {
                Simulate();
                Assert.That(native.IsSleeping(), Is.True, $"step {i}");
            }

            Assert.That(Manager.GetComponentData<LocalTransform>(body).Position.y, Is.EqualTo(1.5f).Within(0.02f));

            Manager.SetComponentData(body, new PhysicsVelocity { Linear = new float3(2f, 0f, 0f) });
            Simulate();
            Assert.That(native.IsSleeping(), Is.False);
        }
        finally
        {
            Manager.DestroyEntity(body);
            Simulate();
        }
    }

    [Test]
    public void AnEntityBodyDoesNotPushASleepingKinematicBody()
    {
        UnityEngine.Rigidbody native = WeightlessBox(new UnityEngine.Vector3(31f, 0f, 0f));
        native.Sleep();
        Assert.That(native.IsSleeping(), Is.True);
        native.isKinematic = true;
        using var box = BoxCollider.Create(new BoxGeometry { Orientation = quaternion.identity, Size = new float3(1f) });
        Entity body = CreateBody(new float3(30f, 0f, 0f));
        try
        {
            Manager.AddComponentData(body, new PhysicsCollider { Value = box });
            Manager.SetComponentData(body, new PhysicsVelocity { Linear = new float3(1f, 0f, 0f) });
            Simulate();

            Assert.That(Manager.GetComponentData<PhysicsVelocity>(body).Linear.x, Is.LessThan(0.05f));
        }
        finally
        {
            Manager.DestroyEntity(body);
            Simulate();
        }
    }

    [TestCase(false)]
    [TestCase(true)]
    public void AnEntityBodyWakesASleepingNativeBody(bool throughJoint)
    {
        UnityEngine.Rigidbody native = WeightlessBox(new UnityEngine.Vector3(31f, 0f, 0f));
        native.Sleep();
        using var box = BoxCollider.Create(new BoxGeometry { Orientation = quaternion.identity, Size = new float3(1f) });
        Entity body = CreateBody(new float3(29f, 0f, 0f));
        Entity link = Entity.Null;
        try
        {
            if (throughJoint)
            {
                Entity other = NativeBodyAt(native.position);
                link = Manager.CreateEntity(typeof(PhysicsWorldIndex), typeof(PhysicsConstrainedBodyPair), typeof(PhysicsJoint));
                var anchor = new BodyFrame(new RigidTransform(quaternion.identity, new float3(2f, 0f, 0f)));
                Manager.SetComponentData(link, new PhysicsConstrainedBodyPair(body, other, enableCollision: false));
                Manager.SetComponentData(link, PhysicsJoint.CreateFixed(anchor, BodyFrame.Identity));
            }
            else
            {
                Manager.AddComponentData(body, new PhysicsCollider { Value = box });
            }

            Manager.SetComponentData(body, new PhysicsVelocity { Linear = new float3(4f, 0f, 0f) });

            Simulate(25);

            Assert.That(native.IsSleeping(), Is.False);
            Assert.That(native.linearVelocity.x, Is.GreaterThan(0.2f));
        }
        finally
        {
            if (link != Entity.Null)
                Manager.DestroyEntity(link);

            Manager.DestroyEntity(body);
            Simulate();
        }
    }

    [TestCase(false)]
    [TestCase(true)]
    public void ACapsuleTurnsInPlaceAcrossAMixedContact(bool entityCapsule)
    {
        const float speed = 4f;
        const int steps = 50;
        using var box = BoxCollider.Create(new BoxGeometry { Orientation = quaternion.identity, Size = new float3(20f, 1f, 20f) });
        using var capsule = CapsuleCollider.Create(new CapsuleGeometry
        {
            Vertex0 = new float3(0f, -0.115f, 0f),
            Vertex1 = new float3(0f, 0.115f, 0f),
            Radius = 0.12f,
        });
        Entity entity;
        UnityEngine.Rigidbody native = null;
        if (entityCapsule)
        {
            Ground();
            entity = CreateBody(new float3(0f, 0.24f, 0f));
            PhysicsMass mass = PhysicsMass.CreateDynamic(capsule.Value.MassProperties, 0.09f);
            mass.InverseInertia.x = 0f;
            mass.InverseInertia.z = 0f;
            Manager.SetComponentData(entity, mass);
            Manager.SetComponentData(entity, new PhysicsGravityFactor { Value = 1f });
            Manager.AddComponentData(entity, new PhysicsCollider { Value = capsule });
        }
        else
        {
            entity = CreateStatic(new float3(0f, -0.5f, 0f), box);
            UnityEngine.GameObject holder = Track(new UnityEngine.GameObject("capsule"));
            holder.transform.position = new UnityEngine.Vector3(0f, 0.24f, 0f);
            var collider = holder.AddComponent<UnityEngine.CapsuleCollider>();
            collider.radius = 0.12f;
            collider.height = 0.47f;
            native = holder.AddComponent<UnityEngine.Rigidbody>();
            native.mass = 0.09f;
            native.constraints = UnityEngine.RigidbodyConstraints.FreezeRotationX | UnityEngine.RigidbodyConstraints.FreezeRotationZ;
        }

        try
        {
            Simulate(25);
            float yaw = 0f;
            float last = Yaw(entity, native);
            for (int i = 0; i < steps; i++)
            {
                if (native != null)
                {
                    native.angularVelocity = speed * UnityEngine.Vector3.up;
                }
                else
                {
                    PhysicsVelocity motion = Manager.GetComponentData<PhysicsVelocity>(entity);
                    motion.Angular = new float3(0f, speed, 0f);
                    Manager.SetComponentData(entity, motion);
                }

                Simulate();
                float now = Yaw(entity, native);
                yaw += UnityEngine.Mathf.DeltaAngle(last, now);
                last = now;
            }

            float commanded = math.degrees(speed * steps * Step);
            Assert.That(yaw, Is.EqualTo(commanded).Within(0.02f * commanded));
            float height = native != null ? native.position.y : Manager.GetComponentData<LocalTransform>(entity).Position.y;
            Assert.That(height, Is.EqualTo(0.235f).Within(0.02f), "it still stands on the ground");
        }
        finally
        {
            Manager.DestroyEntity(entity);
            Simulate();
        }
    }

    private static float Yaw(Entity entity, UnityEngine.Rigidbody native)
    {
        UnityEngine.Quaternion rotation = native != null ? native.rotation : Manager.GetComponentData<LocalTransform>(entity).Rotation;
        return rotation.eulerAngles.y;
    }

    [Test]
    public void AFlatEntityBoxStillStopsSpinning()
    {
        Ground();
        using var box = BoxCollider.Create(new BoxGeometry { Orientation = quaternion.identity, Size = new float3(1f) });
        Entity body = CreateBody(new float3(0f, 0.5f, 0f));
        try
        {
            Manager.AddComponentData(body, new PhysicsCollider { Value = box });
            Manager.SetComponentData(body, PhysicsMass.CreateDynamic(box.Value.MassProperties, 1f));
            Manager.SetComponentData(body, new PhysicsGravityFactor { Value = 1f });
            Simulate(25);
            Manager.SetComponentData(body, new PhysicsVelocity { Angular = new float3(0f, 4f, 0f) });

            Simulate(50);

            Assert.That(Manager.GetComponentData<PhysicsVelocity>(body).Angular.y, Is.EqualTo(0f).Within(0.05f));
        }
        finally
        {
            Manager.DestroyEntity(body);
            Simulate();
        }
    }

    [Test]
    public void AnEntityBoxSlidesAsFarAsANativeBox()
    {
        Ground();
        UnityEngine.Rigidbody native = DynamicBox(new UnityEngine.Vector3(0f, 0.5f, 5f));
        native.GetComponent<UnityEngine.BoxCollider>().material = new UnityEngine.PhysicsMaterial
        {
            dynamicFriction = 0.6f, staticFriction = 0.6f,
        };
        using var box = BoxCollider.Create(new BoxGeometry { Orientation = quaternion.identity, Size = new float3(1f) },
            CollisionFilter.Default, new Material { Friction = 0.6f });
        Entity body = CreateBody(new float3(0f, 0.5f, 0f));
        try
        {
            Manager.AddComponentData(body, new PhysicsCollider { Value = box });
            Manager.SetComponentData(body, PhysicsMass.CreateDynamic(box.Value.MassProperties, 1f));
            Manager.SetComponentData(body, new PhysicsGravityFactor { Value = 1f });
            Simulate(25);
            float nativeStart = native.position.x;
            float entityStart = Manager.GetComponentData<LocalTransform>(body).Position.x;
            native.linearVelocity = new UnityEngine.Vector3(3f, 0f, 0f);
            Manager.SetComponentData(body, new PhysicsVelocity { Linear = new float3(3f, 0f, 0f) });

            Simulate(100);

            float nativeDistance = native.position.x - nativeStart;
            Assert.That(nativeDistance, Is.GreaterThan(0.1f));
            Assert.That(Manager.GetComponentData<LocalTransform>(body).Position.x - entityStart,
                Is.EqualTo(nativeDistance).Within(0.1f * nativeDistance));
        }
        finally
        {
            Manager.DestroyEntity(body);
            Simulate();
        }
    }

    [TestCase(false)]
    [TestCase(true)]
    public void ANativeWheelStandsOnAnEntityBody(bool movingPlatform)
    {
        using var box = BoxCollider.Create(new BoxGeometry { Orientation = quaternion.identity, Size = new float3(20f, 1f, 20f) });
        Entity platform = CreateStatic(new float3(0f, -0.5f, 0f), box);
        if (movingPlatform)
        {
            // Heavy enough that the wheel barely pushes it down. It has no gravity.
            Manager.AddComponentData(platform, new PhysicsVelocity());
            Manager.AddComponentData(platform, PhysicsMass.CreateDynamic(box.Value.MassProperties, 1e7f));
            Manager.AddComponentData(platform, new PhysicsGravityFactor());
            Manager.AddComponent<Simulate>(platform);
        }

        (UnityEngine.Rigidbody body, UnityEngine.WheelCollider wheel) = Unicycle();
        try
        {
            Simulate(200);

            Assert.That(body.position.y, Is.EqualTo(0.85f).Within(0.02f));
            // Unity calls a wheel grounded only when it has a collider to report, which an entity body doesn't have.
            Assert.That(wheel.isGrounded, Is.False);
            Assert.That(wheel.GetGroundHit(out _), Is.False);
            if (movingPlatform)
            {
                Assert.That(Manager.GetComponentData<PhysicsVelocity>(platform).Linear.y, Is.LessThan(0f), "the wheel pushes back");
            }
        }
        finally
        {
            Manager.DestroyEntity(platform);
            Simulate();
        }
    }

    [TestCase("trigger")]
    [TestCase("ignored layer")]
    public void ANativeWheelPassesThroughAnEntityBodyThatItDoesNotCollideWith(string reason)
    {
        CollisionFilter filter = CollisionFilter.Default;
        Material material = Material.Default;
        if (reason == "trigger")
        {
            material.CollisionResponse = CollisionResponsePolicy.RaiseTriggerEvents;
        }
        else
        {
            // The wheel is on layer 0.
            filter.CollidesWith = ~1u;
        }

        using var box = BoxCollider.Create(new BoxGeometry { Orientation = quaternion.identity, Size = new float3(20f, 1f, 20f) },
            filter, material);
        Entity platform = CreateStatic(new float3(0f, -0.5f, 0f), box);
        (UnityEngine.Rigidbody body, UnityEngine.WheelCollider wheel) = Unicycle();
        try
        {
            Simulate(5);

            Assert.That(wheel.isGrounded, Is.False);
            Assert.That(body.linearVelocity.y, Is.EqualTo(5f * Step * Gravity).Within(0.01f));
        }
        finally
        {
            Manager.DestroyEntity(platform);
            Simulate();
        }
    }

    [TestCase(false)]
    [TestCase(true)]
    public void ANativeWheelUsesTheEntityCopyOfAModelCollider(bool ignored)
    {
        // The native platform is only a query proxy. Its entity copy stands 0.1 m lower.
        var source = Box(new UnityEngine.Vector3(0f, -0.5f, 0f), new UnityEngine.Vector3(20f, 1f, 20f)).GetComponent<UnityEngine.BoxCollider>();
        ulong sourceId = UnityEngine.EntityId.ToULong(source.GetEntityId());
        Entity leaf = Manager.CreateEntity(typeof(ModelColliderBinding));
        Manager.SetComponentData(leaf, new ModelColliderBinding { NativeId = sourceId, NativeQueryProxy = true });
        using var sources = new NativeArray<ModelColliderSource>(new[]
        {
            new ModelColliderSource { ColliderId = sourceId, Leaf = leaf },
        }, Allocator.TempJob);
        using var ranges = new NativeArray<ModelColliderRange>(new[]
        {
            new ModelColliderRange { Count = 1, WorldFromBody = new RigidTransform(quaternion.identity, new float3(0f, -0.5f, 0f)) },
        }, Allocator.TempJob);
        using var baked = new NativeArray<ModelColliderBake>(1, Allocator.TempJob);
        UnityEngine.Physics.SyncTransforms();
        ModelColliderBaker.Schedule(sources, ranges, baked).Complete();
        Assert.That(baked[0].Success, Is.True);
        Entity platform = CreateStatic(new float3(0f, -0.6f, 0f), baked[0].Collider);
        (UnityEngine.Rigidbody body, UnityEngine.WheelCollider wheel) = Unicycle();
        try
        {
            if (ignored)
            {
                UnityEngine.Physics.IgnoreCollision(wheel, source);
                Simulate(5);
                Assert.That(wheel.isGrounded, Is.False);
                return;
            }

            Simulate(200);

            Assert.That(body.position.y, Is.EqualTo(0.75f).Within(0.02f));
            Assert.That(wheel.GetGroundHit(out UnityEngine.WheelHit hit), Is.True);
            Assert.That(hit.collider, Is.EqualTo(source));
        }
        finally
        {
            Manager.DestroyEntity(platform);
            Manager.DestroyEntity(leaf);
            Simulate();
            baked[0].Collider.Dispose();
        }
    }

    /// <summary>A 100 kg body on one wheel, which rests with its body at 0.85 m.</summary>
    private (UnityEngine.Rigidbody Body, UnityEngine.WheelCollider Wheel) Unicycle()
    {
        UnityEngine.GameObject chassis = Box(new UnityEngine.Vector3(0f, 0.9f, 0f), new UnityEngine.Vector3(2f, 0.4f, 3f));
        var body = chassis.AddComponent<UnityEngine.Rigidbody>();
        body.mass = 100f;
        body.freezeRotation = true;
        UnityEngine.GameObject holder = Track(new UnityEngine.GameObject("wheel"));
        holder.transform.SetParent(chassis.transform, false);
        holder.transform.localPosition = new UnityEngine.Vector3(0f, -0.2f, 0f);
        var wheel = holder.AddComponent<UnityEngine.WheelCollider>();
        wheel.radius = 0.5f;
        wheel.suspensionDistance = 0.3f;
        wheel.suspensionSpring = new UnityEngine.JointSpring { spring = 35000f, damper = 4500f, targetPosition = 0.5f };
        return (body, wheel);
    }

    [Test]
    public void NativeQueriesFollowANativeBodyThatChangesBetweenSteps()
    {
        Ground();
        UnityEngine.BoxCollider moved = Box(new UnityEngine.Vector3(50f, 1f, 0f), UnityEngine.Vector3.one).GetComponent<UnityEngine.BoxCollider>();
        UnityEngine.GameObject removed = Box(new UnityEngine.Vector3(70f, 1f, 0f), UnityEngine.Vector3.one);
        Entity body = CreateBody(new float3(0f, 3f, 0f));
        try
        {
            Simulate();
            Assert.That(HitsNative(50f), Is.True);
            Assert.That(HitsNative(70f), Is.True);

            moved.transform.position += UnityEngine.Vector3.right * 5f;
            UnityEngine.Physics.SyncTransforms();
            Assert.That(HitsNative(50f), Is.False, "the old position");
            Assert.That(HitsNative(55f), Is.True, "the new position");

            // Resizing a box replaces its collider, and the mixed world must not keep the old one.
            moved.size = new UnityEngine.Vector3(5f, 1f, 1f);
            UnityEngine.Object.DestroyImmediate(removed);
            Assert.That(HitsNative(57f), Is.True, "the new size");
            Assert.That(HitsNative(70f), Is.False, "the removed box");
            PhysicsWorld mixed = SolvedWorld();
            Assert.That(mixed.GetRigidBodyIndex(body), Is.GreaterThanOrEqualTo(0), "the mixed world stays published");
            Assert.That(CastMixed(in mixed, 70f), Is.False, "the removed box in the mixed world");
            CastMixed(in mixed, 50f);

            Simulate();
            Assert.That(HitsNative(57f), Is.True, "the new size after a step");
            Assert.That(HitsNative(50f), Is.False, "the old position after a step");
            mixed = SolvedWorld();
            Assert.That(CastMixed(in mixed, 57f), Is.True, "the mixed world after a step");
        }
        finally
        {
            Manager.DestroyEntity(body);
            Simulate();
        }
    }

    private static bool HitsNative(float x) =>
        UnityEngine.Physics.Raycast(new UnityEngine.Vector3(x, 4f, 0f), UnityEngine.Vector3.down, 6f);

    private static bool CastMixed(in PhysicsWorld world, float x) => world.CollisionWorld.CastRay(new RaycastInput
    {
        Start = new float3(x, 4f, 0f),
        End = new float3(x, -2f, 0f),
        Filter = CollisionFilter.Default,
    });

    private static Entity CreateStatic(float3 position, BlobAssetReference<Collider> collider)
    {
        Entity body = Manager.CreateEntity(typeof(PhysicsWorldIndex), typeof(LocalTransform), typeof(PhysicsCollider));
        Manager.SetComponentData(body, LocalTransform.FromPosition(position));
        Manager.SetComponentData(body, new PhysicsCollider { Value = collider });
        return body;
    }

    [TestCase(0f, 6f)]
    [TestCase(2f, 2f)]
    [TestCase(8f, 6f)]
    public void ASpinLimitOfZeroMeansNoLimit(float limit, float expected)
    {
        Ground();
        Entity body = CreateBody(new float3(30f, 5f, 0f));
        try
        {
            Manager.AddComponentData(body, new BodyPhysicsControl { MaxAngularVelocity = limit, DisableCollisions = true });
            Manager.SetComponentData(body, new PhysicsVelocity { Angular = new float3(0f, 6f, 0f) });

            Simulate(5);

            Assert.That(Manager.GetComponentData<PhysicsVelocity>(body).Angular.y, Is.EqualTo(expected).Within(0.01f));
        }
        finally
        {
            Manager.DestroyEntity(body);
            Simulate();
        }
    }

    private static Entity NativeBodyAt(float3 position)
    {
        using EntityQuery query = Manager.CreateEntityQuery(ComponentType.ReadOnly<BodyOwner>(),
            ComponentType.ReadOnly<LocalTransform>());
        using NativeArray<Entity> bodies = query.ToEntityArray(Allocator.Temp);
        for (int i = 0; i < bodies.Length; i++)
        {
            if (math.distance(Manager.GetComponentData<LocalTransform>(bodies[i]).Position, position) < 0.001f)
                return bodies[i];
        }

        throw new System.InvalidOperationException("The native test body has no bound entity.");
    }

    [Test]
    public void AJointBreakPublishesOnceAndLeavesTheSolver()
    {
        Ground();
        Entity a = CreateBody(new float3(30f, 0f, 0f));
        Entity b = CreateBody(new float3(32f, 0f, 0f));
        Entity link = Manager.CreateEntity(typeof(PhysicsWorldIndex), typeof(PhysicsConstrainedBodyPair),
            typeof(PhysicsJoint));
        try
        {
            var anchor = new BodyFrame(new RigidTransform(quaternion.identity, new float3(2f, 0f, 0f)));
            Manager.SetComponentData(link, new PhysicsConstrainedBodyPair(a, b, enableCollision: false));
            Manager.SetComponentData(link, PhysicsJoint.CreateFixed(anchor, BodyFrame.Identity));
            using var commands = new EntityCommandBuffer(Allocator.Temp);
            BodyJointBreak.Track(commands, link, new BodyJointBreakLimits { Force = 1f, Torque = float.PositiveInfinity });
            commands.Playback(Manager);
            Manager.SetComponentData(a, new PhysicsVelocity { Linear = new float3(4f, 0f, 0f) });

            Simulate();
            Assert.That(Manager.IsComponentEnabled<BodyJointBreak>(link), Is.True);
            using EntityQuery callbacks = Manager.CreateEntityQuery(ComponentType.ReadOnly<BodyPhysicsCallbacks>());
            var events = callbacks.GetSingleton<BodyPhysicsCallbacks>().JointBreaks.AsReader();
            int records = 0;
            for (int chunk = 0; chunk < events.ForEachCount; chunk++)
            {
                int count = events.BeginForEachIndex(chunk);
                for (int index = 0; index < count; index++)
                {
                    BodyJointBreakNotification record = events.Read<BodyJointBreakNotification>();
                    Assert.That(record.Joint, Is.EqualTo(link));
                    Assert.That(record.Break.Force, Is.GreaterThan(1f));
                    records++;
                }

                events.EndForEachIndex();
            }

            Assert.That(records, Is.EqualTo(1));
            Simulate();
            Assert.That(SolvedWorld().GetJointIndex(link), Is.EqualTo(-1));
            Assert.That(callbacks.GetSingleton<BodyPhysicsCallbacks>().JointBreaks.Count(), Is.Zero);
        }
        finally
        {
            Manager.DestroyEntity(link);
            Manager.DestroyEntity(a);
            Manager.DestroyEntity(b);
            Simulate();
        }
    }

    [Test]
    public void AContactReportsTheVelocityOfTheTipThatHits()
    {
        Ground();
        using var beam = BoxCollider.Create(new BoxGeometry
        {
            Orientation = quaternion.identity, Size = new float3(4f, 1f, 1f),
        });
        const float tilt = 0.3f;
        var center = new float3(0f, 2f * math.sin(tilt) + 0.5f * math.cos(tilt), 0f);
        var spin = new float3(0f, 0f, 2f);
        Entity body = CreateBody(center);
        try
        {
            using var commands = new EntityCommandBuffer(Allocator.Temp);
            BodyContactEvents.Enable(commands, body);
            commands.AddComponent(body, new PhysicsCollider { Value = beam });
            commands.Playback(Manager);
            Manager.SetComponentData(body, LocalTransform.FromPositionRotation(center, quaternion.RotateZ(tilt)));
            Manager.SetComponentData(body, new PhysicsVelocity { Angular = spin });

            Simulate();

            DynamicBuffer<BodyContactEvent> events = Manager.GetBuffer<BodyContactEvent>(body);
            Assert.That(events.Length, Is.EqualTo(1));
            float3 expected = math.cross(spin, events[0].Position - center);
            Assert.That(expected.y, Is.LessThan(-3f));
            Assert.That(math.distance(events[0].RelativeVelocity, expected), Is.LessThan(0.02f),
                $"expected {expected}, got {events[0].RelativeVelocity}");
        }
        finally
        {
            Manager.DestroyEntity(body);
            Simulate();
        }
    }

    [TestCase(false)]
    [TestCase(true)]
    public void ContactPhasesIdentifyTheNativeCollider(bool trigger)
    {
        var ground = Ground().GetComponent<UnityEngine.BoxCollider>();
        ground.isTrigger = trigger;
        ulong nativeId = UnityEngine.EntityId.ToULong(ground.GetEntityId());
        using var box = BoxCollider.Create(new BoxGeometry { Orientation = quaternion.identity, Size = new float3(1f) });
        Entity body = CreateBody(new float3(0f, 0.48f, 0f));
        try
        {
            using var commands = new EntityCommandBuffer(Allocator.Temp);
            BodyContactEvents.Enable(commands, body);
            commands.AddComponent(body, new PhysicsCollider { Value = box });
            commands.Playback(Manager);
            Manager.SetComponentData(body, new PhysicsGravityFactor { Value = 1f });

            Simulate();
            AssertContact(body, nativeId, trigger, BodyContactPhase.Enter);
            Simulate();
            AssertContact(body, nativeId, trigger, BodyContactPhase.Stay);

            Manager.SetComponentData(body, LocalTransform.FromPosition(new float3(32f, 5f, 0f)));
            Simulate();
            AssertContact(body, nativeId, trigger, BodyContactPhase.Exit);
            Simulate();
            Assert.That(Manager.GetBuffer<BodyContactEvent>(body).Length, Is.Zero);
        }
        finally
        {
            Manager.DestroyEntity(body);
            Simulate();
        }
    }

    [Test]
    public void AnEntityJointHoldsItsWorldAnchorUnderGravity()
    {
        Ground();
        float3 position = new(35.5f, 6f, -8f);
        Entity body = CreateBody(position);
        Entity link = Manager.CreateEntity(typeof(PhysicsWorldIndex), typeof(PhysicsConstrainedBodyPair),
            typeof(PhysicsJoint));
        try
        {
            Manager.SetComponentData(link, new PhysicsConstrainedBodyPair(body, Entity.Null, enableCollision: false));
            var anchor = new BodyFrame(new RigidTransform(quaternion.identity, position));
            Manager.SetComponentData(link, PhysicsJoint.CreateFixed(BodyFrame.Identity, anchor));
            Manager.SetComponentData(body, new PhysicsGravityFactor { Value = 1f });
            Simulate(8);

            PhysicsWorldSingleton world = SolvedState();
            float3 solved = world.PhysicsWorld.Bodies[world.GetRigidBodyIndex(body)].WorldFromBody.pos;
            Assert.That(math.distance(solved, position), Is.LessThan(0.002f));
            LocalTransform transform = Manager.GetComponentData<LocalTransform>(body);
            Assert.That(math.distance(transform.Position, position), Is.LessThan(0.002f));
        }
        finally
        {
            Manager.DestroyEntity(link);
            Manager.DestroyEntity(body);
            Simulate();
        }
    }

    private static void AssertContact(Entity body, ulong collider, bool trigger, BodyContactPhase phase)
    {
        DynamicBuffer<BodyContactEvent> events = Manager.GetBuffer<BodyContactEvent>(body);
        Assert.That(events.Length, Is.EqualTo(1));
        Assert.That(events[0].OtherNativeCollider, Is.EqualTo(collider));
        Assert.That(events[0].IsTrigger, Is.EqualTo(trigger));
        Assert.That(events[0].Phase, Is.EqualTo(phase));

        using EntityQuery callbacks = Manager.CreateEntityQuery(ComponentType.ReadOnly<BodyPhysicsCallbacks>());
        var published = callbacks.GetSingleton<BodyPhysicsCallbacks>().Contacts.AsReader();
        Assert.That(published.ForEachCount, Is.EqualTo(1));
        Assert.That(published.BeginForEachIndex(0), Is.EqualTo(1));
        BodyContactNotification record = published.Read<BodyContactNotification>();
        published.EndForEachIndex();
        Assert.That(record.Body, Is.EqualTo(body));
        Assert.That(record.Contact.OtherNativeCollider, Is.EqualTo(collider));
        Assert.That(record.Contact.Phase, Is.EqualTo(phase));
    }

    private static Entity CreateBody(float3 position)
    {
        Entity body = Manager.CreateEntity(typeof(PhysicsWorldIndex), typeof(LocalTransform), typeof(PhysicsVelocity),
            typeof(PhysicsMass), typeof(PhysicsGravityFactor), typeof(Simulate));
        Manager.SetComponentData(body, LocalTransform.FromPosition(position));
        Manager.SetComponentData(body, PhysicsMass.CreateDynamic(MassProperties.UnitSphere, 1.0f));
        return body;
    }

    private static PhysicsWorld SolvedWorld() => SolvedState().PhysicsWorld;

    private static PhysicsWorldSingleton SolvedState()
    {
        using EntityQuery worlds = Manager.CreateEntityQuery(ComponentType.ReadOnly<PhysicsWorldSingleton>());
        return worlds.GetSingleton<PhysicsWorldSingleton>();
    }
}
