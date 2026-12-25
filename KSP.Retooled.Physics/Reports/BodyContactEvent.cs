using Unity.Entities;
using Unity.Collections;
using Unity.Mathematics;
using Unity.Physics;

namespace KSP.Retooled.Physics;

public enum BodyContactPhase : byte
{
    Enter,
    Stay,
    Exit,
}

/// <summary>A contact or trigger between a pair of collider leaves. Positions use Unity coordinates.</summary>
[InternalBufferCapacity(2)]
public struct BodyContactEvent : IBufferElementData
{
    public Entity OtherBody;
    public Entity Shape;
    public Entity OtherShape;
    public ulong OtherNativeCollider;
    public ColliderKey Collider;
    public ColliderKey OtherCollider;
    public float3 Position;
    public float3 Normal;

    /// <summary>
    /// The velocity of this body relative to the other one, at <see cref="Position"/> and before the collision.
    /// It has the opposite sign of <see cref="UnityEngine.Collision.relativeVelocity"/>.
    /// </summary>
    public float3 RelativeVelocity;

    public float Impulse;
    public bool IsTrigger;
    public BodyContactPhase Phase;

    internal readonly int ComparePair(in BodyContactEvent other)
    {
        int result = OtherBody.CompareTo(other.OtherBody);
        if (result != 0)
            return result;

        result = OtherNativeCollider.CompareTo(other.OtherNativeCollider);
        if (result != 0)
            return result;

        result = Shape.CompareTo(other.Shape);
        if (result != 0)
            return result;

        result = OtherShape.CompareTo(other.OtherShape);
        if (result != 0)
            return result;

        if (Shape != Entity.Null && (OtherShape != Entity.Null || OtherNativeCollider != 0))
            return IsTrigger.CompareTo(other.IsTrigger);

        result = Collider.Value.CompareTo(other.Collider.Value);
        if (result != 0)
            return result;

        result = OtherCollider.Value.CompareTo(other.OtherCollider.Value);
        if (result != 0)
            return result;

        return IsTrigger.CompareTo(other.IsTrigger);
    }
}

public static class BodyContactEvents
{
    /// <summary>Receives mixed contact events on a body entity after each step in the default scene.</summary>
    public static void Enable(EntityCommandBuffer commands, Entity body)
    {
        commands.AddComponent<Reports.ContactInbox>(body);
        commands.AddBuffer<Reports.PendingBodyContact>(body);
        commands.AddBuffer<BodyContactEvent>(body);
    }
}

public struct BodyContactNotification
{
    public Entity Body;
    public BodyContactEvent Contact;
}

/// <summary>Dispatch records from the latest completed step of the default physics scene.</summary>
public struct BodyPhysicsCallbacks : IComponentData
{
    public uint Step { get; internal set; }
    public NativeStream Contacts { get; internal set; }
    public NativeStream JointBreaks { get; internal set; }
}
