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
    /// Tests that the parts of a locked section stay where their joints hold them. One test runs for many steps far
    /// from the origin. The other test lets a joint give way under a load, and then checks the joint after it locks
    /// again.
    /// </summary>
    public unsafe class LockedSectionDriftTests : PhysicsScene
    {
        private const float PartMass = 4.0f;

        private int wasFusedParts;
        private int wasMinimumParts;

        /// <summary>
        /// The number of parts at which these tests switch to the fused job. int.MaxValue keeps the solve in
        /// substeps, and zero uses the default threshold.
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
        /// Makes a joint like the one that stock KSP puts between two parts. It is three joints around a stack node.
        /// Their anchors and their twist are locked, and drives hold their swing. The backend turns the three joints
        /// into one hard edge.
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
        /// Returns the distance in metres between the two anchors of a joint. The rotated offsets are only about a
        /// metre long, so float is exact enough for them. We add the positions in double, because the positions can
        /// be kilometres from the origin.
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
        /// A free stack of parts drifts and turns slowly, two kilometres from the origin. At that distance, a float
        /// position is rounded to about a tenth of a millimetre. The joints carry no load, so every edge stays
        /// locked.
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

            // We give each part the velocity that it would have if the whole stack turned about its middle as one
            // rigid body.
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
        /// We bend a joint past the load at which it gives way. Then we hold it under a load that is below the relock
        /// threshold, and then we remove the load. The joint may lock again only after its spring has brought it
        /// back. So it should end at rest, and not at the bend that it had under the smaller load. A single joint holds
        /// the node, as on a small or surface-attached part, so the swing spring is the part of the joint that
        /// bends.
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
        /// Returns the angle in degrees between the orientations of two bodies. We don't use Quaternion.Angle, because
        /// it returns zero for angles below about a tenth of a degree, and these tests check angles in that range.
        /// </summary>
        private static float BendAngle(Rigidbody upper, Rigidbody lower)
        {
            Quaternion relative = Quaternion.Inverse(upper.rotation) * lower.rotation;
            float sine = new Vector3(relative.x, relative.y, relative.z).magnitude;
            return 2.0f * Mathf.Asin(Mathf.Min(1.0f, sine)) * Mathf.Rad2Deg;
        }

        /// <summary>
        /// Bends the joint between the two bodies for the given number of steps. It applies equal and opposite torques
        /// to the bodies, about one of the joint's swing axes.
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
    /// Runs the tests in LockedSectionDriftTests with the default number of parts at which the solver uses the fused
    /// job.
    /// </summary>
    public class FusedLockedSectionDriftTests : LockedSectionDriftTests
    {
        protected override int FusedParts => 0;
    }
}
