using Unity.Entities;
using Unity.Mathematics;

namespace Unity.Physics;

/// <summary>Force and torque magnitudes that an entity joint can withstand.</summary>
public struct BodyJointBreakLimits : IComponentData
{
    public float Force;
    public float Torque;
}

public struct BodyJointBreakNotification
{
    public Entity Joint;
    public BodyJointBreak Break;
}

/// <summary>Enable after a joint breaks. The solver excludes enabled joints until their owner removes them.</summary>
public struct BodyJointBreak : IComponentData, IEnableableComponent
{
    public float Force;
    public float Torque;

    internal float3 LinearImpulse;
    internal float3 AngularImpulse;
    internal int Gate;

    public static void Track(EntityCommandBuffer commands, Entity joint, in BodyJointBreakLimits limits)
    {
        commands.AddComponent(joint, limits);
        commands.AddComponent<BodyJointBreak>(joint);
        commands.SetComponentEnabled<BodyJointBreak>(joint, false);
    }
}
