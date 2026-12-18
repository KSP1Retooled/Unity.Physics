using PhysicsScene = KSP.Retooled.Physics.Tests.Scenes.PhysicsScene;
using NUnit.Framework;
using UnityEngine;

namespace KSP.Retooled.Physics.Tests.Conformance.Contacts
{
    /// <summary>
    /// Test a light body that is turned in place by setting its angular velocity on every step, as the game turns a
    /// character: on the ground, on another body, or held against one with no gravity. The body turns freely
    /// through <see cref="ContactTwist"/>, which PhysX does not need.
    /// </summary>
    public class ContactTwistTests : PhysicsScene
    {
        private const int Steps = 50;

        /// <summary>A capsule standing on the ground on one contact point, settled.</summary>
        private Rigidbody StandingCapsule(bool turnsFreely)
        {
            Ground();
            GameObject capsule = Track(new GameObject("capsule"));
            capsule.transform.position = new Vector3(0.0f, 0.5f, 0.0f);
            CapsuleCollider collider = capsule.AddComponent<CapsuleCollider>();
            collider.radius = 0.25f;
            collider.height = 1.0f;
            Rigidbody body = capsule.AddComponent<Rigidbody>();
            body.mass = 0.09f;
            Simulate(25);

            if (turnsFreely && BackendInfo.IsRetooled)
            {
                Assert.IsTrue(ContactTwist.SetResisted(collider, false), "the collider has a body in the backend");
            }

            return body;
        }

        /// <summary>The angle in degrees that the body turns about the vertical while its spin is set on every step.</summary>
        private static float YawWhileTurning(Rigidbody body, float radiansPerSecond, float walk = 0.0f)
        {
            float yaw = 0.0f;
            float last = body.rotation.eulerAngles.y;
            for (int i = 0; i < Steps; i++)
            {
                body.angularVelocity = radiansPerSecond * Vector3.up;
                body.linearVelocity = new Vector3(walk, body.linearVelocity.y, 0.0f);
                Simulate();
                float now = body.rotation.eulerAngles.y;
                yaw += Mathf.DeltaAngle(last, now);
                last = now;
            }

            return yaw;
        }

        private static float Commanded(float radiansPerSecond)
        {
            return radiansPerSecond * Steps * Step * Mathf.Rad2Deg;
        }

        [TestCase(4.0f)]
        [TestCase(1.0f)]
        [TestCase(0.25f)]
        public void ABodyThatTurnsFreelyTurnsAsFastAsItIsSet(float radiansPerSecond)
        {
            Rigidbody body = StandingCapsule(true);

            float yaw = YawWhileTurning(body, radiansPerSecond);

            Assert.That(yaw, Is.EqualTo(Commanded(radiansPerSecond)).Within(0.02f * Commanded(radiansPerSecond)));
        }

        [Test]
        public void ItTurnsAsFastWhileItWalks()
        {
            Rigidbody body = StandingCapsule(true);

            float yaw = YawWhileTurning(body, 4.0f, 0.8f);

            Assert.That(yaw, Is.EqualTo(Commanded(4.0f)).Within(0.02f * Commanded(4.0f)));
        }

        [Test]
        public void ItStaysOnTheGroundWhereItStood()
        {
            Rigidbody body = StandingCapsule(true);
            Vector3 stood = body.position;

            YawWhileTurning(body, 4.0f);

            AssertVector(stood, body.position, 0.005f, "position");
        }

        [Test]
        public void ItKeepsItsFrictionAgainstSliding()
        {
            Rigidbody free = StandingCapsule(true);
            float freeSlide = SlideAfterAPush(free);
            DestroyAll();
            Rigidbody resisted = StandingCapsule(false);
            float resistedSlide = SlideAfterAPush(resisted);

            Assert.That(freeSlide, Is.GreaterThan(0.05f), "the push moves it");
            Assert.That(freeSlide, Is.EqualTo(resistedSlide).Within(0.02f * resistedSlide));
        }

        /// <summary>How far the body slides before its friction stops it.</summary>
        private static float SlideAfterAPush(Rigidbody body)
        {
            float start = body.position.x;
            body.linearVelocity = new Vector3(2.0f, 0.0f, 0.0f);
            Simulate(100);
            return body.position.x - start;
        }

        /// <summary>A capsule that turns freely, settled on a heavy box that lies on the ground.</summary>
        private Rigidbody CapsuleOnAHull(out Rigidbody hull)
        {
            Ground();
            hull = DynamicBox(new Vector3(0.0f, 0.5f, 0.0f), 1000.0f);
            hull.transform.localScale = new Vector3(4.0f, 1.0f, 4.0f);
            GameObject capsule = Track(new GameObject("capsule"));
            capsule.transform.position = new Vector3(0.0f, 1.5f, 0.0f);
            CapsuleCollider collider = capsule.AddComponent<CapsuleCollider>();
            collider.radius = 0.25f;
            collider.height = 1.0f;
            Rigidbody body = capsule.AddComponent<Rigidbody>();
            body.mass = 0.09f;
            Simulate(25);

            if (BackendInfo.IsRetooled)
            {
                Assert.IsTrue(ContactTwist.SetResisted(collider, false), "the collider has a body in the backend");
            }

            return body;
        }

        [TestCase(4.0f)]
        [TestCase(0.25f)]
        public void ItTurnsAsFastStandingOnAnotherBody(float radiansPerSecond)
        {
            Rigidbody body = CapsuleOnAHull(out _);

            float yaw = YawWhileTurning(body, radiansPerSecond);

            Assert.That(yaw, Is.EqualTo(Commanded(radiansPerSecond)).Within(0.02f * Commanded(radiansPerSecond)));
        }

        [Test]
        public void ItDoesNotTurnTheBodyItStandsOn()
        {
            Rigidbody body = CapsuleOnAHull(out Rigidbody hull);
            Quaternion lay = hull.rotation;

            YawWhileTurning(body, 4.0f);

            Assert.That(Quaternion.Angle(lay, hull.rotation), Is.LessThan(0.05f));
        }

        // A character held to a hull where nothing weighs anything, as by magnetic boots
        [TestCase(4.0f)]
        [TestCase(0.25f)]
        public void ItTurnsAsFastHeldAgainstABodyWithNoGravity(float radiansPerSecond)
        {
            UnityEngine.Physics.gravity = Vector3.zero;
            Rigidbody body = CapsuleOnAHull(out Rigidbody hull);
            hull.isKinematic = true;
            float yaw = 0.0f;
            float last = body.rotation.eulerAngles.y;
            for (int i = 0; i < Steps; i++)
            {
                body.AddForce(new Vector3(0.0f, Gravity, 0.0f), ForceMode.Acceleration);
                body.angularVelocity = radiansPerSecond * Vector3.up;
                Simulate();
                float now = body.rotation.eulerAngles.y;
                yaw += Mathf.DeltaAngle(last, now);
                last = now;
            }

            Assert.That(yaw, Is.EqualTo(Commanded(radiansPerSecond)).Within(0.02f * Commanded(radiansPerSecond)));
        }

        [Test]
        public void ABodyNotToldToStillResistsItsTurn()
        {
            if (!BackendInfo.IsRetooled)
            {
                Assert.Ignore("PhysX has no friction about the normal of a contact at one point.");
            }

            Rigidbody body = StandingCapsule(false);

            float yaw = YawWhileTurning(body, 1.0f);

            Assert.That(yaw, Is.LessThan(0.5f * Commanded(1.0f)));
        }

        [Test]
        public void TurningFreelyCanBeTakenBack()
        {
            if (!BackendInfo.IsRetooled)
            {
                Assert.Ignore("PhysX has no friction about the normal of a contact at one point.");
            }

            Rigidbody body = StandingCapsule(true);
            ContactTwist.SetResisted(body.GetComponent<Collider>(), true);

            float yaw = YawWhileTurning(body, 1.0f);

            Assert.That(yaw, Is.LessThan(0.5f * Commanded(1.0f)));
        }
    }
}
