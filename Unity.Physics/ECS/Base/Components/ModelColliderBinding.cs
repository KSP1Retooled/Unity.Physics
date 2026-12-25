using Unity.Collections.LowLevel.Unsafe;
using Unity.Entities;
using Unity.Jobs;

namespace Unity.Physics;

/// <summary>Identifies the Unity collider that supplied a model leaf.</summary>
public struct ModelColliderBinding : IComponentData
{
    public ulong NativeId;
    public bool NativeQueryProxy;
}

public struct ModelColliderGroup
{
    public Entity Part;
    public Entity Vessel;
    public bool SameVesselCollision;
}

/// <summary>
/// Collision ownership for the next solve. Set EntityOrderVersion when preparing the maps and keep them alive
/// through that solve.
/// </summary>
public struct ModelColliderStepGroups : IComponentData
{
    public UnsafeParallelHashMap<Entity, ModelColliderGroup> Leaves;
    public UnsafeParallelHashMap<Entity, EntityWheelMount> Wheels;
    public JobHandle Ready;
    public int EntityOrderVersion;
}
