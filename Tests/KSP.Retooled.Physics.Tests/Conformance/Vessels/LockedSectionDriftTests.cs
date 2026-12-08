using PhysicsScene = KSP.Retooled.Physics.Tests.Scenes.PhysicsScene;
using KSP.Retooled.Physics.Diagnostics;
using KSP.Retooled.Physics.Stepping;
using System.Collections.Generic;
using NUnit.Framework;
using Unity.Mathematics;
using Unity.Physics.Configuration;
using UnityEngine;

namespace KSP.Retooled.Physics.Tests.Conformance.Vessels
{
    /// <summary>
    /// Test that the parts of a locked section stay where their joints hold them: over many steps far from the
    /// origin, and after a joint that gave way under load locks again.
    /// </summary>
    public unsafe class LockedSectionDriftTests : PhysicsScene
    {
        private const float PartMass = 4.0f;

        private int wasFusedParts;
        private int wasMinimumParts;

        /// <summary>
        /// Fused-job part threshold for these tests. int.MaxValue keeps substep solving; zero uses the default.
        /// </summary>
        protected virtual int FusedParts => int.MaxValue;

        private static int VesselCount() => StepEntryPoints.Current->VesselSet.VesselCount;

        [SetUp]
        public void ConfigureVesselSizes()
        {
            if (!BackendInfo.IsRetooled)
            {
                Assert.Ignore("Vessels are part of the Unity Physics backend.");
            }

            EnvironmentSwitches.Read();
            wasMinimumParts = VesselSwitches.MinimumParts;
            wasFusedParts = SolverSwitches.FusedVesselParts;
            if (FusedParts > 0)
            {
                SolverSwitches.FusedVesselParts = FusedParts;
            }

            TearDownScene();
            SetUpScene();
            VesselSwitches.MinimumParts = 2;
            ForestDiagnostics.ForgetIslands();
        }

        [TearDown]
        public void RestoreSwitch()
        {
            VesselSwitches.MinimumParts = wasMinimumParts;
            SolverSwitches.FusedVesselParts = wasFusedParts;
        }

        /// <summary>
        /// A stock part joint: three joints over a stack node, anchors and twist locked, swing held by drives. The backend
        /// makes one hard edge of them.
        /// </summary>
        private static ConfigurableJoint[] StackJoint(Rigidbody host, Rigidbody target, Vector3 node, float spring, float damper)
        {
            var joints = new ConfigurableJoint[3];
            for (int i = 0; i < 3; i++)
            {
                Vector3 offset = Quaternion.AngleAxis(120.0f * i, Vector3.up) * new Vector3(0.3f, 0.0f, 0.0f);
                ConfigurableJoint joint = host.gameObject.AddComponent<ConfigurableJoint>();
                joint.connectedBody = target;
                joint.autoConfigureConnectedAnchor = false;
                joint.anchor = host.transform.InverseTransformPoint(node + offset);
                joint.connectedAnchor = target.transform.InverseTransformPoint(node + offset);
                joint.xMotion = joint.yMotion = joint.zMotion = ConfigurableJointMotion.Locked;
                joint.angularXMotion = ConfigurableJointMotion.Locked;
                joint.angularYMotion = joint.angularZMotion = ConfigurableJointMotion.Limited;
                joint.angularYLimit = new SoftJointLimit { limit = 177.0f };
                joint.angularZLimit = new SoftJointLimit { limit = 177.0f };
                joint.rotationDriveMode = RotationDriveMode.XYAndZ;
                joint.angularYZDrive = new JointDrive { positionSpring = spring, positionDamper = damper, maximumForce = 1e20f };
                joints[i] = joint;
            }

            return joints;
        }

        /// <summary>
        /// The distance in metres between a joint's two anchors. The rotated offsets are a metre or so long, so they are
        /// exact enough in float; the positions are added in double because they can be kilometres from the origin.
        /// </summary>
        private static double AnchorGap(ConfigurableJoint joint)
        {
            Transform host = joint.transform;
            Transform target = joint.connectedBody.transform;
            double3 hostPoint = (double3)(float3)host.position + (double3)(float3)(host.rotation * joint.anchor);
            double3 targetPoint = (double3)(float3)target.position + (double3)(float3)(target.rotation * joint.connectedAnchor);
            return math.length(hostPoint - targetPoint);
        }

        private static long LockedEdges()
        {
            ForestDiagnostics.GetSectionCounts(out _, out _, out _, out _, out _, out _, out _, out long locked);
            return locked;
        }

        /// <summary>
        /// A free stack that drifts and turns slowly two kilometres from the origin, where a float position is rounded to
        /// about a tenth of a millimetre. Its joints carry no load, so every edge stays locked.
        /// </summary>
        [Test]
        public void ALockedStackFarFromTheOriginKeepsItsJointsSeated()
        {
            const int count = 6;
            var origin = new Vector3(2000.0f, 300.0f, 1500.0f);
            var velocity = new Vector3(20.0f, -3.0f, 15.0f);
            var spin = new Vector3(0.004f, 0.019f, 0.005f);

            var bodies = new List<Rigidbody>();
            var joints = new List<ConfigurableJoint>();
            for (int i = 0; i < count; i++)
            {
                Rigidbody body = Box(origin + new Vector3(0.0f, -i, 0.0f), new Vector3(0.8f, 1.0f, 0.8f)).AddComponent<Rigidbody>();
                body.mass = PartMass;
                body.useGravity = false;
                body.linearDamping = 0.0f;
                body.angularDamping = 0.0f;
                body.sleepThreshold = 0.0f;
                bodies.Add(body);
                if (i > 0)
                {
                    joints.AddRange(StackJoint(body, bodies[i - 1], origin + new Vector3(0.0f, 0.5f - i, 0.0f), 20000.0f, 200.0f));
                }
            }

            // The whole stack turns about its middle as one rigid body.
            Vector3 centre = origin + new Vector3(0.0f, -0.5f * (count - 1), 0.0f);
            foreach (Rigidbody body in bodies)
            {
                body.angularVelocity = spin;
                body.linearVelocity = velocity + Vector3.Cross(spin, body.position - centre);
            }

            Simulate();
            Assert.That(VesselCount(), Is.GreaterThan(0), "the stack is a vessel");
            Assert.That(LockedEdges(), Is.EqualTo(count - 1), "every edge starts locked");

            Simulate(2999);
            Assert.That(LockedEdges(), Is.EqualTo(count - 1), "every edge is still locked");

            double worst = 0.0;
            foreach (ConfigurableJoint joint in joints)
            {
                worst = math.max(worst, AnchorGap(joint));
            }

            Debug.Log($"[LockedSectionDriftTests] far stack: the widest anchor gap after 3000 steps is {worst * 1000.0:F3} mm");
            Assert.That(worst, Is.LessThan(1e-3), "anchor gap in metres");
        }

        /// <summary>
        /// A joint is bent past its yield load, then held under a load too small to keep it yielding, then released. It
        /// may lock again only once its spring has brought it back, so it ends at rest and not at the bend it had while
        /// the smaller load was on it. One joint holds the node, as on a small or surface-attached part, so the swing
        /// spring is what bends.
        /// </summary>
        [Test]
        public void AJointThatGaveWayLocksOnlyOnceItIsBackAtRest()
        {
            Vector3 point = Vector3.up * 5.0f;
            Rigidbody upper = WeightlessBox(point + 0.5f * Vector3.up, 10.0f);
            Rigidbody lower = WeightlessBox(point - 0.5f * Vector3.up, 10.0f);
            upper.sleepThreshold = lower.sleepThreshold = 0.0f;
            upper.angularDamping = lower.angularDamping = 0.0f;

            ConfigurableJoint joint = lower.gameObject.AddComponent<ConfigurableJoint>();
            joint.connectedBody = upper;
            joint.autoConfigureConnectedAnchor = false;
            joint.anchor = lower.transform.InverseTransformPoint(point);
            joint.connectedAnchor = upper.transform.InverseTransformPoint(point);
            joint.xMotion = joint.yMotion = joint.zMotion = ConfigurableJointMotion.Locked;
            joint.angularXMotion = ConfigurableJointMotion.Locked;
            joint.angularYMotion = joint.angularZMotion = ConfigurableJointMotion.Limited;
            joint.angularYLimit = new SoftJointLimit { limit = 177.0f };
            joint.angularZLimit = new SoftJointLimit { limit = 177.0f };
            joint.rotationDriveMode = RotationDriveMode.XYAndZ;
            joint.angularYZDrive = new JointDrive { positionSpring = 2000.0f, positionDamper = 100.0f, maximumForce = 1e20f };
            joint.breakTorque = 100.0f;

            Simulate(20);
            Assert.That(VesselCount(), Is.GreaterThan(0), "the pair is a vessel");
            Assert.That(LockedEdges(), Is.EqualTo(1), "the edge starts locked");

            Bend(upper, lower, 80.0f, 100);
            Assert.That(LockedEdges(), Is.Zero, "the edge gives way under most of its break torque");
            float bent = BendAngle(upper, lower);

            Bend(upper, lower, 20.0f, 200);
            float held = BendAngle(upper, lower);

            Simulate(300);
            float released = BendAngle(upper, lower);
            Debug.Log($"[LockedSectionDriftTests] bend: {bent:F4} degrees at yield, {held:F4} under the small load, {released:F4} after release, {LockedEdges()} locked");
            Assert.That(joint != null, "the joint holds");
            Assert.That(bent, Is.GreaterThan(1.0f), "bend in degrees under the large load");
            Assert.That(LockedEdges(), Is.EqualTo(1), "the edge locks again once the load is gone");
            Assert.That(released, Is.LessThan(0.01f), "bend in degrees after release");
        }

        /// <summary>
        /// The angle in degrees between two bodies' orientations. Quaternion.Angle returns zero below about a tenth of a
        /// degree, which is the range these tests look at.
        /// </summary>
        private static float BendAngle(Rigidbody upper, Rigidbody lower)
        {
            Quaternion relative = Quaternion.Inverse(upper.rotation) * lower.rotation;
            float sine = new Vector3(relative.x, relative.y, relative.z).magnitude;
            return 2.0f * Mathf.Asin(Mathf.Min(1.0f, sine)) * Mathf.Rad2Deg;
        }

        /// <summary>
        /// Bends the joint between the two bodies with equal and opposite torques about a swing axis for some steps.
        /// </summary>
        private static void Bend(Rigidbody upper, Rigidbody lower, float torque, int steps)
        {
            for (int step = 0; step < steps; step++)
            {
                upper.AddTorque(torque * Vector3.forward);
                lower.AddTorque(torque * Vector3.back);
                Simulate();
            }
        }
    }

    /// <summary>
    /// Runs LockedSectionDriftTests at the configured minimum size for fused solving.
    /// </summary>
    public class FusedLockedSectionDriftTests : LockedSectionDriftTests
    {
        protected override int FusedParts => 0;
    }
}
