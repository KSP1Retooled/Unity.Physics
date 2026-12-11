using Unity.Entities;

namespace Unity.Physics;

public enum EntityJointDriveMode : byte
{
    Position,
    Rotation,
    AngularVelocity,
}

/// <summary>Drive settings owned by a joint entity. Force limits use newtons or newton metres.</summary>
public struct EntityJointDrive : IComponentData, IEnableableComponent
{
    public EntityJointDriveMode Mode;
    public float Target;
    public float MaximumForce;
    public float Frequency;
    public float DampingRatio;
}
