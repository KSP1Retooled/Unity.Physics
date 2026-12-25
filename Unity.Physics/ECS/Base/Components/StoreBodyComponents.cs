using Unity.Entities;
using Unity.Mathematics;
using UnityEngine;

namespace Unity.Physics;

// Components for Rigidbody state not represented by Unity.Physics and Unity.Transforms.
// Vectors use world space unless their names specify local space.

/// <summary>
/// Original Rigidbody mass and inertia values. These cannot always be recovered from inverse PhysicsMass
/// values.
/// </summary>
internal struct BodyMass : IComponentData
{
    public float Mass;

    /// <summary>Stores the principal moments of inertia in the frame specified by PhysicsMass.Transform.</summary>
    public float3 Inertia;
}

/// <summary>Defines the limits on the velocity of a rigid body.</summary>
internal struct BodyLimits : IComponentData
{
    public float MaxLinearVelocity;
    public float MaxAngularVelocity;
    public float MaxDepenetrationVelocity;
}

/// <summary>Tracks how close a rigid body is to falling asleep.</summary>
internal struct BodySleep : IComponentData
{
    public float WakeCounter;
    public float Threshold;

    /// <summary>Stores the sum of linear velocities since the body last had enough energy to stay awake.</summary>
    public float3 LinearSum;

    /// <summary>
    /// Stores the sum of angular velocities in the inertia frame, over the same period as <see cref="LinearSum"/>.
    /// </summary>
    public float3 AngularSum;
}

/// <summary>
/// Accumulates world-space forces and torques between steps. A step consumes these values once.
/// </summary>
public struct BodyForces : IComponentData
{
    /// <summary>Stores ForceMode.Force in newtons. During the step, it is scaled by dt / mass.</summary>
    public float3 Force;

    /// <summary>Stores ForceMode.Force in newton metres. During the step, it is scaled by dt / inertia.</summary>
    public float3 Torque;

    /// <summary>Stores ForceMode.Acceleration in m/s². During the step, it is scaled by dt.</summary>
    public float3 Acceleration;

    /// <summary>Stores ForceMode.Acceleration in rad/s². During the step, it is scaled by dt.</summary>
    public float3 AngularAcceleration;

    /// <summary>Stores ForceMode.Impulse in newton seconds. During the step, it is scaled by 1 / mass.</summary>
    public float3 Impulse;

    /// <summary>
    /// Stores ForceMode.Impulse in newton metre seconds. During the step, it is scaled by 1 / inertia.
    /// </summary>
    public float3 AngularImpulse;

    /// <summary>Stores ForceMode.VelocityChange in m/s.</summary>
    public float3 VelocityChange;

    /// <summary>Stores ForceMode.VelocityChange in rad/s.</summary>
    public float3 AngularVelocityChange;

    /// <summary>Queues a world-space force using the units specified by <paramref name="mode"/>.</summary>
    public void AddForce(float3 force, ForceMode mode = ForceMode.Force)
    {
        switch (mode)
        {
            case ForceMode.Force:
                Force += force;
                break;
            case ForceMode.Acceleration:
                Acceleration += force;
                break;
            case ForceMode.Impulse:
                Impulse += force;
                break;
            case ForceMode.VelocityChange:
                VelocityChange += force;
                break;
        }
    }

    /// <summary>Queues a world-space torque using the units specified by <paramref name="mode"/>.</summary>
    public void AddTorque(float3 torque, ForceMode mode = ForceMode.Force)
    {
        switch (mode)
        {
            case ForceMode.Force:
                Torque += torque;
                break;
            case ForceMode.Acceleration:
                AngularAcceleration += torque;
                break;
            case ForceMode.Impulse:
                AngularImpulse += torque;
                break;
            case ForceMode.VelocityChange:
                AngularVelocityChange += torque;
                break;
        }
    }

    /// <summary>Queues a force and its torque about the center of mass. Both positions are in world space.</summary>
    public void AddForceAtPosition(float3 force, float3 position, float3 centerOfMass, ForceMode mode = ForceMode.Force)
    {
        AddForce(force, mode);
        AddTorque(math.cross(position - centerOfMass, force), mode);
    }

    /// <summary>
    /// Applies the queued changes to an awake dynamic body's velocity and clears them. The caller owns wake state,
    /// gravity, damping and velocity limits. Angular velocity uses the principal axes of inertia.
    /// </summary>
    public void Consume(ref PhysicsVelocity velocity, in PhysicsMass mass, quaternion bodyRotation, float deltaTime)
    {
        velocity.Linear += (Force * mass.InverseMass + Acceleration) * deltaTime;
        velocity.Linear += Impulse * mass.InverseMass + VelocityChange;

        quaternion inertiaFromWorld = math.conjugate(math.mul(bodyRotation, mass.Transform.rot));
        float3 torqueImpulse = Torque * deltaTime + AngularImpulse;
        float3 acceleration = AngularAcceleration * deltaTime + AngularVelocityChange;
        float3 angular = velocity.Angular + math.rotate(inertiaFromWorld, acceleration);
        velocity.Angular = angular + math.rotate(inertiaFromWorld, torqueImpulse) * mass.InverseInertia;

        this = default;
    }
}

/// <summary>Stores the pose that a kinematic rigid body should reach by the next step.</summary>
internal struct BodyTarget : IComponentData
{
    public quaternion Rotation;
    public float3 Position;
}
