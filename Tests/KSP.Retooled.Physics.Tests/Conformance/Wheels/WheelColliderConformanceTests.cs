using PhysicsScene = KSP.Retooled.Physics.Tests.Scenes.PhysicsScene;
using NUnit.Framework;
using UnityEngine;

namespace KSP.Retooled.Physics.Tests.Conformance.Wheels
{
    /// <summary>
    /// Test WheelCollider suspension, query filtering and sprung mass distribution.
    /// Disable tyre friction to match KSP's externally controlled tyres.
    /// </summary>
    public class WheelColliderConformanceTests : PhysicsScene
    {
        private const float Radius = 0.5f;
        private const float Travel = 0.3f;

        private Rigidbody Chassis(Vector3 position, float mass, bool freezeRotation = true)
        {
            GameObject chassis = Track(new GameObject("chassis"));
            chassis.transform.position = position;
            chassis.AddComponent<BoxCollider>().size = new Vector3(2.0f, 0.4f, 3.0f);
            Rigidbody body = chassis.AddComponent<Rigidbody>();
            body.mass = mass;
            body.freezeRotation = freezeRotation;
            return body;
        }

        /// <summary>Creates a wheel at the given position relative to its body, with tyre friction disabled.</summary>
        private WheelCollider Wheel(Rigidbody chassis, Vector3 local)
        {
            GameObject holder = Track(new GameObject("wheel"));
            holder.transform.SetParent(chassis.transform, false);
            holder.transform.localPosition = local;
            WheelCollider wheel = holder.AddComponent<WheelCollider>();
            wheel.radius = Radius;
            wheel.suspensionDistance = Travel;
            wheel.suspensionSpring = new JointSpring { spring = 35000.0f, damper = 4500.0f, targetPosition = 0.5f };
            WheelFrictionCurve forward = wheel.forwardFriction;
            forward.stiffness = 0.0f;
            wheel.forwardFriction = forward;
            WheelFrictionCurve sideways = wheel.sidewaysFriction;
            sideways.stiffness = 0.0f;
            wheel.sidewaysFriction = sideways;
            return wheel;
        }

        /// <summary>A 100 kg body standing on one wheel under its centre, which can't tip over.</summary>
        private (Rigidbody Body, WheelCollider Wheel) Unicycle(float height = 0.95f)
        {
            Rigidbody body = Chassis(new Vector3(0.0f, height, 0.0f), 100.0f);
            return (body, Wheel(body, new Vector3(0.0f, -0.2f, 0.0f)));
        }

        [Test]
        public void AWheelHoldsItsBodyWithTheSuspensionAtItsTargetPosition()
        {
            Ground();
            (Rigidbody body, WheelCollider wheel) = Unicycle(1.5f);

            Simulate(200);

            // At rest the wheel sits halfway down its travel, its centre a radius above the ground.
            Assert.That(body.position.y, Is.EqualTo(0.2f + Radius + Travel * 0.5f).Within(0.01f));
            wheel.GetWorldPose(out Vector3 centre, out _);
            Assert.That(centre.y, Is.EqualTo(Radius).Within(0.01f));
            Assert.That(body.linearVelocity.magnitude, Is.LessThan(0.01f));
        }

        [Test]
        public void ABottomedOutSuspensionHoldsItsBodyButReportsOnlyTheSpring()
        {
            Ground();
            (Rigidbody body, WheelCollider wheel) = Unicycle();

            // Apply more downward force than the spring can support at full compression. Its maximum support force is
            // the sprung weight plus the spring force at that compression.
            for (int i = 0; i < 200; i++)
            {
                body.AddForce(Vector3.down * 10000.0f);
                Simulate();
            }

            // The body stops with the wheel at the top of its travel, well short of its box touching the ground.
            Assert.That(body.position.y, Is.EqualTo(0.2f + Radius).Within(0.01f));
            Assert.IsTrue(wheel.GetGroundHit(out WheelHit hit));
            Assert.That(hit.force, Is.EqualTo(100.0f * 9.81f + 35000.0f * Travel * 0.5f).Within(50.0f));
        }

        [TestCase(40.0f)]
        [TestCase(-40.0f)]
        public void ALeaningBodyLandingHardWhileRollingStopsAtFullCompression(float speed)
        {
            // PhysX's suspension-axis stop can lift or sink a tilted vehicle. The direct solver would apply its
            // full impulse.
            Assume.That(BackendInfo.IsRetooled);

            Box(new Vector3(0.0f, -0.5f, 0.0f), new Vector3(20.0f, 1.0f, 600.0f));
            (Rigidbody body, WheelCollider wheel) = Unicycle(1.2f);
            // Heavy enough to bottom the suspension out, and leaning like an aircraft touching down nose up.
            body.mass = 5000.0f;
            body.transform.rotation = Quaternion.Euler(-5.0f, 0.0f, 0.0f);
            body.linearVelocity = new Vector3(0.0f, -4.0f, speed);

            float lowest = float.MaxValue;
            float fastestUp = 0.0f;
            for (int i = 0; i < 30; i++)
            {
                Simulate();
                lowest = Mathf.Min(lowest, body.position.y);
                fastestUp = Mathf.Max(fastestUp, body.linearVelocity.y);
            }

            // Rolling either way, the stop holds the body where the wheel bottoms out, without throwing it back up.
            Assert.IsTrue(wheel.isGrounded);
            Assert.That(lowest, Is.EqualTo(0.2f + Radius).Within(0.02f));
            Assert.That(fastestUp, Is.LessThan(1.0f));
        }

        /// <summary>A flat 20 m square mesh at height zero, facing up, like a patch of the game's terrain.</summary>
        private GameObject MeshGround()
        {
            var mesh = new Mesh
            {
                vertices = new[] { new Vector3(-10.0f, 0.0f, -10.0f), new Vector3(-10.0f, 0.0f, 10.0f), new Vector3(10.0f, 0.0f, 10.0f), new Vector3(10.0f, 0.0f, -10.0f) },
                triangles = new[] { 0, 1, 2, 0, 2, 3 },
            };
            mesh.RecalculateNormals();
            GameObject ground = Track(new GameObject("mesh ground"));
            ground.AddComponent<MeshCollider>().sharedMesh = mesh;
            return ground;
        }

        // depth is how far the wheel centre at full compression starts below the mesh, in wheel radii.
        [TestCase(0.4f, true)]
        [TestCase(0.9f, true)]
        [TestCase(1.05f, false)]
        [TestCase(1.4f, false)]
        public void AWheelSunkBelowAMeshFindsItWithinOneRadius(float depth, bool found)
        {
            // In Unity, the wheel's centre setting is where the wheel sits at full compression. PhysX starts the
            // suspension ray at the top of the tyre in that position. So PhysX still finds a mesh above the wheel
            // centre, if the mesh is less than one radius above it. Deeper than that, the ray starts under the mesh
            // and misses it. Landing legs on a reloaded vessel can start below the terrain like this (game issue 509).
            MeshGround();
            Rigidbody body = Chassis(new Vector3(0.0f, 1.0f - depth * Radius, 0.0f), 100.0f);
            WheelCollider wheel = Wheel(body, new Vector3(0.0f, -1.0f, 0.0f));
            UnityEngine.Physics.SyncTransforms();

            Simulate();
            Assert.That(wheel.isGrounded, Is.EqualTo(found));

            Simulate(99);
            if (found)
            {
                // The stop lifts the body out, and the spring then holds it at the same height as in PhysX.
                Assert.IsTrue(wheel.isGrounded);
                Assert.That(body.position.y, Is.EqualTo(1.648f).Within(0.01f));
            }
            else
            {
                // The body falls until its box rests on the mesh.
                Assert.IsFalse(wheel.isGrounded);
                Assert.That(body.position.y, Is.EqualTo(0.2f).Within(0.01f));
            }
        }

        [TestCase(4000.0f, 9.81f, true)]
        [TestCase(4000.0f, 1.13f, true)]
        [TestCase(8000.0f, 9.81f, false)]
        public void AHeavyPodStandsOnTheStopsOfLightLegs(float podMass, float gravity, bool mesh)
        {
            // After a vessel reloads, the game's landing legs have springs that carry only the legs' own weight (game
            // issue 509). VPWheelCollider sets that floor when the game's spring rate is zero. Each leg's suspension
            // then bottoms out, and the leg's stop has to carry a quarter of the pod. The legs and wheel match the
            // smallest stock leg, the LT-05. PhysX lets these wheels sink 4 to 7 cm into the ground at Kerbin's
            // gravity, so this check is for the Retooled backend only.
            Assume.That(BackendInfo.IsRetooled);
            const float legMass = 55.0f;
            const float legRadius = 0.1f;
            const float legTravel = 0.8f;
            const float wheelBelowLeg = 0.5f;
            Vector3 previousGravity = UnityEngine.Physics.gravity;
            UnityEngine.Physics.gravity = new Vector3(0.0f, -gravity, 0.0f);
            try
            {
                if (mesh)
                {
                    MeshGround();
                }
                else
                {
                    Ground();
                }

                GameObject podObject = Track(new GameObject("pod"));
                podObject.transform.position = new Vector3(0.0f, 1.2f, 0.0f);
                podObject.AddComponent<BoxCollider>().size = new Vector3(1.5f, 1.0f, 1.5f);
                Rigidbody pod = podObject.AddComponent<Rigidbody>();
                pod.mass = podMass;

                var legs = new Rigidbody[4];
                var wheels = new WheelCollider[4];
                for (int i = 0; i < 4; i++)
                {
                    GameObject legObject = Track(new GameObject("leg"));
                    // The wheel centre at full compression starts a radius above the ground, touching it.
                    legObject.transform.position = new Vector3(i % 2 == 0 ? -1.2f : 1.2f, legRadius + wheelBelowLeg, i < 2 ? -1.2f : 1.2f);
                    legObject.AddComponent<BoxCollider>().size = new Vector3(0.2f, 0.2f, 0.2f);
                    Rigidbody leg = legObject.AddComponent<Rigidbody>();
                    leg.mass = legMass;
                    legs[i] = leg;

                    ConfigurableJoint joint = legObject.AddComponent<ConfigurableJoint>();
                    joint.connectedBody = pod;
                    joint.xMotion = joint.yMotion = joint.zMotion = ConfigurableJointMotion.Locked;
                    joint.angularXMotion = joint.angularYMotion = joint.angularZMotion = ConfigurableJointMotion.Locked;

                    GameObject holder = Track(new GameObject("wheel"));
                    holder.transform.SetParent(legObject.transform, false);
                    holder.transform.localPosition = new Vector3(0.0f, -wheelBelowLeg, 0.0f);
                    WheelCollider wheel = holder.AddComponent<WheelCollider>();
                    wheel.radius = legRadius;
                    wheel.suspensionDistance = legTravel;
                    wheel.suspensionSpring = new JointSpring { spring = legMass * gravity / legTravel, damper = 0.1f, targetPosition = 1.0f };
                    WheelFrictionCurve forward = wheel.forwardFriction;
                    forward.stiffness = 0.0f;
                    wheel.forwardFriction = forward;
                    WheelFrictionCurve sideways = wheel.sidewaysFriction;
                    sideways.stiffness = 0.0f;
                    wheel.sidewaysFriction = sideways;
                    wheels[i] = wheel;
                }

                UnityEngine.Physics.SyncTransforms();
                float deepest = 0.0f;
                for (int step = 0; step < 150; step++)
                {
                    Simulate();
                    for (int i = 0; i < 4; i++)
                    {
                        Assert.IsTrue(wheels[i].isGrounded);
                        deepest = Mathf.Max(deepest, legRadius - (legs[i].position.y - wheelBelowLeg));
                    }
                }

                // The stops hold each wheel within a centimetre of the ground surface.
                Assert.That(deepest, Is.LessThan(0.01f));
                Assert.That(pod.linearVelocity.magnitude, Is.LessThan(0.01f));
            }
            finally
            {
                UnityEngine.Physics.gravity = previousGravity;
            }
        }

        [Test]
        public void AWheelReportsTheGroundUnderIt()
        {
            GameObject ground = Ground();
            (_, WheelCollider wheel) = Unicycle();

            Simulate(25);

            Assert.IsTrue(wheel.isGrounded);
            Assert.IsTrue(wheel.GetGroundHit(out WheelHit hit));
            Assert.AreSame(ground.GetComponent<Collider>(), hit.collider);
            AssertVector(Vector3.zero, hit.point, 0.01f, "point");
            AssertVector(Vector3.up, hit.normal, 0.001f, "normal");
            AssertVector(Vector3.forward, hit.forwardDir, 0.001f, "forward");
            AssertVector(Vector3.right, hit.sidewaysDir, 0.001f, "sideways");
        }

        [Test]
        public void AWheelInTheAirReportsNoGround()
        {
            (_, WheelCollider wheel) = Unicycle();

            Simulate(5);

            Assert.IsFalse(wheel.isGrounded);
            Assert.IsFalse(wheel.GetGroundHit(out WheelHit hit));
            Assert.IsNull(hit.collider);
        }

        [Test]
        public void AWheelPassesThroughAColliderItIgnores()
        {
            GameObject ground = Ground();
            (_, WheelCollider wheel) = Unicycle();
            UnityEngine.Physics.IgnoreCollision(wheel, ground.GetComponent<Collider>());

            Simulate(25);

            Assert.IsFalse(wheel.isGrounded);
        }

        [Test]
        public void AWheelPassesThroughALayerItDoesNotCollideWith()
        {
            GameObject ground = Ground();
            ground.layer = 30;
            (_, WheelCollider wheel) = Unicycle();
            wheel.gameObject.layer = 26;

            // The layer matrix is a project setting, which the editor saves, so the test leaves it as it found it.
            bool ignored = UnityEngine.Physics.GetIgnoreLayerCollision(26, 30);
            UnityEngine.Physics.IgnoreLayerCollision(26, 30, true);
            try
            {
                Simulate(25);
                Assert.IsFalse(wheel.isGrounded);
            }
            finally
            {
                UnityEngine.Physics.IgnoreLayerCollision(26, 30, ignored);
            }
        }

        /// <summary>As above, but the layers stop colliding before the wheel and the ground are made.</summary>
        [Test]
        public void AWheelMadeOnALayerItDoesNotCollideWithPassesThrough()
        {
            bool ignored = UnityEngine.Physics.GetIgnoreLayerCollision(26, 30);
            UnityEngine.Physics.IgnoreLayerCollision(26, 30, true);
            try
            {
                GameObject ground = Ground();
                ground.layer = 30;
                (_, WheelCollider wheel) = Unicycle();
                wheel.gameObject.layer = 26;
                Simulate(25);
                Assert.IsFalse(wheel.isGrounded);
            }
            finally
            {
                UnityEngine.Physics.IgnoreLayerCollision(26, 30, ignored);
            }
        }

        [Test]
        public void AWheelPassesThroughATrigger()
        {
            Ground().GetComponent<Collider>().isTrigger = true;
            (_, WheelCollider wheel) = Unicycle();

            Simulate(25);

            Assert.IsFalse(wheel.isGrounded);
        }

        [Test]
        public void AWheelPushesDownADynamicBodyItStandsOn()
        {
            Rigidbody floor = DynamicBox(new Vector3(0.0f, -0.5f, 0.0f), 1000.0f);
            floor.transform.localScale = new Vector3(6.0f, 1.0f, 6.0f);
            floor.useGravity = false;
            floor.constraints = RigidbodyConstraints.FreezeRotation | RigidbodyConstraints.FreezePositionX | RigidbodyConstraints.FreezePositionZ;
            (_, WheelCollider wheel) = Unicycle();

            Simulate(25);

            Assert.IsTrue(wheel.isGrounded);
            Assert.That(floor.position.y, Is.LessThan(-0.55f), "the wheel's push sends the weightless floor down");
        }

        [Test]
        public void AWheelWithoutFrictionSlidesDownASlope()
        {
            GameObject slope = Box(Vector3.zero, new Vector3(200.0f, 1.0f, 200.0f));
            slope.transform.rotation = Quaternion.Euler(0.0f, 0.0f, 15.0f);
            slope.transform.position = slope.transform.rotation * new Vector3(0.0f, -0.5f, 0.0f);
            (Rigidbody body, WheelCollider wheel) = Unicycle(2.0f);

            Simulate(50);
            Vector3 before = body.linearVelocity;
            Simulate(50);

            // The suspension pushes along the ground's normal, so the level body slides as on frictionless ice.
            Assert.IsTrue(wheel.isGrounded);
            float acceleration = (body.linearVelocity - before).magnitude / (50 * Step);
            Assert.That(acceleration, Is.EqualTo(-Gravity * Mathf.Sin(15.0f * Mathf.Deg2Rad)).Within(0.1f));
        }

        [Test]
        public void SprungMassesBalanceFourWheelsAboutTheCentreOfMass()
        {
            Ground();
            Rigidbody body = Chassis(new Vector3(0.0f, 1.0f, 0.0f), 400.0f, false);
            body.centerOfMass = new Vector3(0.2f, 0.0f, 0.5f);
            WheelCollider[] wheels =
            {
                Wheel(body, new Vector3(-1.0f, -0.2f, 1.2f)),
                Wheel(body, new Vector3(1.0f, -0.2f, 1.2f)),
                Wheel(body, new Vector3(-1.0f, -0.2f, -1.2f)),
                Wheel(body, new Vector3(1.0f, -0.2f, -1.2f)),
            };

            Simulate();

            // PhysX chooses wheel masses that sum to the body's mass and balance it about its centre of mass.
            // Of all sets that satisfy those conditions, it chooses the one with the smallest sum of squared masses.
            float[] expected = { 121.6667f, 161.6667f, 38.3333f, 78.3333f };
            for (int i = 0; i < wheels.Length; i++)
            {
                Assert.That(wheels[i].sprungMass, Is.EqualTo(expected[i]).Within(0.01f), $"wheel {i}");
            }
        }

        [Test]
        public void SprungMassesBalanceWheelsInALine()
        {
            Ground();
            Rigidbody body = Chassis(new Vector3(0.0f, 1.0f, 0.0f), 300.0f, false);
            body.centerOfMass = new Vector3(0.0f, 0.0f, 0.4f);
            WheelCollider front = Wheel(body, new Vector3(0.0f, -0.2f, 1.2f));
            WheelCollider back = Wheel(body, new Vector3(0.0f, -0.2f, -1.2f));

            Simulate();

            Assert.That(front.sprungMass, Is.EqualTo(200.0f).Within(0.01f));
            Assert.That(back.sprungMass, Is.EqualTo(100.0f).Within(0.01f));
        }

        [Test]
        public void ALoneWheelCarriesTheWholeBody()
        {
            (Rigidbody body, WheelCollider wheel) = Unicycle();

            Simulate();
            Assert.That(wheel.sprungMass, Is.EqualTo(100.0f).Within(0.01f));

            body.mass = 250.0f;
            Simulate();
            Assert.That(wheel.sprungMass, Is.EqualTo(250.0f).Within(0.01f));
        }

        [TestCase(2.0f, 0.0f, 1.1071f)]
        [TestCase(1.0f, 5.0f, 0.1651f)]
        [TestCase(0.0f, 5.0f, 0.0f)]
        public void SidewaysSlipIsTheAngleOfTheWheelsSlide(float across, float along, float slip)
        {
            Ground();
            (Rigidbody body, WheelCollider wheel) = Unicycle();
            Simulate(30);

            body.linearVelocity = new Vector3(across, 0.0f, along);
            Simulate();

            Assert.IsTrue(wheel.GetGroundHit(out WheelHit hit));
            Assert.That(hit.sidewaysSlip, Is.EqualTo(slip).Within(0.005f));
        }

        [Test]
        public void SteeringTurnsTheWheelsHeading()
        {
            Ground();
            (_, WheelCollider wheel) = Unicycle();
            wheel.steerAngle = 30.0f;

            Simulate(5);

            Assert.IsTrue(wheel.GetGroundHit(out WheelHit hit));
            AssertVector(new Vector3(0.5f, 0.0f, 0.866f), hit.forwardDir, 0.001f, "forward");
            AssertVector(new Vector3(0.866f, 0.0f, -0.5f), hit.sidewaysDir, 0.001f, "sideways");
        }

        [Test]
        public void AMotorSpinsAWheelByItsInertia()
        {
            Ground();
            (_, WheelCollider wheel) = Unicycle();
            wheel.wheelDampingRate = 0.0f;
            wheel.motorTorque = 10.0f;

            Simulate(50);

            // A 20 kg wheel of radius 0.5 has an inertia of 2.5 kg m², so 10 N m spins it up by 4 rad/s a second.
            Assert.That(wheel.rpm, Is.EqualTo(4.0f * 60.0f / (2.0f * Mathf.PI)).Within(0.2f));
        }

        [Test]
        public void WheelsKeepWorkingAsOthersComeAndGo()
        {
            Ground();
            Rigidbody body = Chassis(new Vector3(0.0f, 0.95f, 0.0f), 300.0f);
            WheelCollider first = Wheel(body, new Vector3(0.0f, -0.2f, 1.0f));
            WheelCollider second = Wheel(body, new Vector3(-1.0f, -0.2f, -1.0f));
            WheelCollider third = Wheel(body, new Vector3(1.0f, -0.2f, -1.0f));
            Simulate(25);
            Assert.IsTrue(first.isGrounded && second.isGrounded && third.isGrounded);

            Object.DestroyImmediate(second);
            Simulate(25);
            Assert.IsTrue(first.isGrounded && third.isGrounded);

            first.enabled = false;
            Simulate();
            first.enabled = true;
            Simulate(25);
            Assert.IsTrue(first.isGrounded && third.isGrounded);
        }

        [Test]
        public void DestroyingTheGroundUnderAWheelLeavesItHanging()
        {
            GameObject ground = Ground();
            (_, WheelCollider wheel) = Unicycle();
            Simulate(25);
            Assert.IsTrue(wheel.isGrounded);

            Object.DestroyImmediate(ground.GetComponent<Collider>());
            Simulate();

            Assert.IsFalse(wheel.isGrounded);
        }
    }
}
