using NUnit.Framework;
using KSP.Retooled.Physics.Entities;
using Unity.Collections;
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

    private static Entity CreateBody(float3 position)
    {
        Entity body = Manager.CreateEntity(typeof(PhysicsWorldIndex), typeof(LocalTransform), typeof(PhysicsVelocity),
            typeof(PhysicsMass), typeof(PhysicsGravityFactor), typeof(Simulate));
        Manager.SetComponentData(body, LocalTransform.FromPosition(position));
        Manager.SetComponentData(body, PhysicsMass.CreateDynamic(MassProperties.UnitSphere, 1.0f));
        return body;
    }

    private static PhysicsWorld SolvedWorld()
    {
        using EntityQuery worlds = Manager.CreateEntityQuery(ComponentType.ReadOnly<PhysicsWorldSingleton>());
        return worlds.GetSingleton<PhysicsWorldSingleton>().PhysicsWorld;
    }
}
