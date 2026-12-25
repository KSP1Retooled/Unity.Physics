using Unity.Collections.LowLevel.Unsafe;
using Unity.Entities;
using Unity.Physics.Collision.Colliders.Building;
using Unity.Physics.Collision.Filter.Groups;
using Unity.Physics.Store.Bodies;
using Unity.Physics.Store.Shapes;
using Unity.Physics.Store.World;

namespace Unity.Physics.Stepping;

internal struct ModelColliderEntry
{
    internal ulong NativeId;
    internal ModelColliderGroup Group;
}

internal unsafe struct ModelColliderFilters
{
    internal UnsafeParallelHashMap<Entity, ModelColliderEntry> Shapes;
    internal UnsafeParallelHashMap<ulong, byte> Proxies;

    internal bool Ignores(StoreGlobals* globals, BodyData* store, in RigidBody a, ColliderKey keyA,
        in RigidBody b, ColliderKey keyB)
    {
        ModelColliderEntry filterA = default;
        ModelColliderEntry filterB = default;
        ShapeData* nativeA = Shape(globals, store, in a, keyA, ref filterA);
        ShapeData* nativeB = Shape(globals, store, in b, keyB, ref filterB);
        if ((!a.EntityOwned && IsProxy(globals, nativeA)) || (!b.EntityOwned && IsProxy(globals, nativeB)))
            return true;

        if (IsInactive(filterA.NativeId, nativeA) || IsInactive(filterB.NativeId, nativeB))
            return true;

        if (!a.EntityOwned && !b.EntityOwned)
            return false;

        ModelColliderGroup groupA = filterA.Group;
        ModelColliderGroup groupB = filterB.Group;
        if (groupA.Vessel != Entity.Null && groupA.Vessel == groupB.Vessel)
        {
            if (groupA.Part == groupB.Part || !groupA.SameVesselCollision || !groupB.SameVesselCollision)
                return true;
        }

        return nativeA != null && nativeB != null && IgnoreTable.Ignores(globals, nativeA, nativeB);
    }

    internal bool IsInactive(StoreGlobals* globals, in RigidBody body, ColliderKey key)
    {
        Entity leaf = EntityColliderQueries.ShapeOf(in body, key);
        if (!Shapes.TryGetValue(leaf, out ModelColliderEntry entry))
            return false;

        Shape* shape = GroupTable.ShapeOfCollider(globals, entry.NativeId);
        if (shape == null)
            return entry.NativeId != 0;

        return IsInactive(entry.NativeId, &shape->data);
    }

    /// <summary>The native shape that an entity collider was copied from, or null.</summary>
    internal ShapeData* SourceOf(StoreGlobals* globals, in RigidBody body, ColliderKey key)
    {
        Entity leaf = EntityColliderQueries.ShapeOf(in body, key);
        if (!Shapes.TryGetValue(leaf, out ModelColliderEntry entry))
            return null;

        Shape* shape = GroupTable.ShapeOfCollider(globals, entry.NativeId);
        return shape != null ? &shape->data : null;
    }

    private static bool IsInactive(ulong id, ShapeData* shape) =>
        id != 0 && (shape == null || shape->collisionDisabled != 0);

    private ShapeData* Shape(StoreGlobals* globals, BodyData* store, in RigidBody body, ColliderKey key,
        ref ModelColliderEntry filter)
    {
        if (body.EntityOwned)
        {
            Entity leaf = EntityColliderQueries.ShapeOf(in body, key);
            if (!Shapes.TryGetValue(leaf, out filter))
                return null;

            Shape* source = GroupTable.ShapeOfCollider(globals, filter.NativeId);
            if (source == null)
                return null;

            return &source->data;
        }

        BodyData* row = store + body.Entity.Index;
        int index = ColliderBuilder.ShapeIndexOf(body.Collider, key, ColliderBuilder.FirstSupported(row));
        return row->shapes[index];
    }

    internal bool IsProxy(StoreGlobals* globals, ShapeData* shape)
    {
        return shape != null && shape->userData != null
            && Proxies.ContainsKey(*(ulong*)((byte*)shape->userData + globals->engineObjectIdOffset));
    }
}
