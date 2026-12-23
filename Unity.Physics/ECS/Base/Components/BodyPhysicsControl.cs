using Unity.Entities;

namespace Unity.Physics;

public struct BodyPhysicsControl : IComponentData
{
    /// <summary>The fastest spin in rad/s, or 0 for no limit.</summary>
    public float MaxAngularVelocity;

    public bool DisableCollisions;
}
