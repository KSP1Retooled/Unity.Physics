using NUnit.Framework;
using Unity.Mathematics;
using Unity.Physics;
using UnityEngine;

namespace KSP.Retooled.Physics.Tests;

public class BodyForceTests
{
    [TestCase(ForceMode.Force, 0.5f, 0.25f)]
    [TestCase(ForceMode.Acceleration, 1.0f, 1.0f)]
    [TestCase(ForceMode.Impulse, 1.0f, 0.5f)]
    [TestCase(ForceMode.VelocityChange, 2.0f, 2.0f)]
    public void AStepConsumesForcesInTheirOwnUnits(ForceMode mode, float speed, float spin)
    {
        var mass = new PhysicsMass
        {
            Transform = RigidTransform.identity,
            InverseMass = 0.5f,
            InverseInertia = new float3(0.25f, 0.125f, 0.0625f)
        };
        var forces = new BodyForces();
        forces.AddForce(new float3(2.0f, 0.0f, 0.0f), mode);
        forces.AddTorque(new float3(2.0f, 0.0f, 0.0f), mode);

        var velocity = new PhysicsVelocity();
        forces.Consume(ref velocity, in mass, quaternion.identity, 0.5f);
        Assert.That(velocity.Linear, Is.EqualTo(new float3(speed, 0.0f, 0.0f)));
        Assert.That(velocity.Angular, Is.EqualTo(new float3(spin, 0.0f, 0.0f)));

        forces.Consume(ref velocity, in mass, quaternion.identity, 0.5f);
        Assert.That(velocity.Linear, Is.EqualTo(new float3(speed, 0.0f, 0.0f)));
        Assert.That(velocity.Angular, Is.EqualTo(new float3(spin, 0.0f, 0.0f)));
    }

    [Test]
    public void AnOffCenterForceTurnsTheBodyAboutItsPrincipalAxes()
    {
        quaternion rotation = quaternion.RotateZ(math.PI * 0.5f);
        var mass = new PhysicsMass
        {
            Transform = new RigidTransform(quaternion.RotateX(math.PI * 0.5f), float3.zero),
            InverseMass = 0.5f,
            InverseInertia = new float3(0.25f, 0.125f, 0.0625f)
        };
        float3 center = new(3.0f, 4.0f, 5.0f);
        var forces = new BodyForces();
        forces.AddForceAtPosition(new float3(0.0f, 2.0f, 0.0f), center + new float3(2.0f, 0.0f, 0.0f), center);
        forces.AddForce(new float3(0.0f, 0.5f, 0.0f), ForceMode.VelocityChange);

        var velocity = new PhysicsVelocity();
        forces.Consume(ref velocity, in mass, rotation, 0.5f);

        Assert.That(velocity.Linear, Is.EqualTo(new float3(0.0f, 1.0f, 0.0f)));
        Assert.That(math.distance(velocity.Angular, new float3(0.0f, 0.25f, 0.0f)), Is.LessThan(1e-6f));
    }
}
