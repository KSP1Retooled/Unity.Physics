using Unity.Entities;

namespace Unity.Physics;

public struct BodyPhysicsControl : IComponentData
{
    public float MaxAngularVelocity;
    public bool DisableCollisions;
}
