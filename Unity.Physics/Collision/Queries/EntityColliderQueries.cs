using Unity.Collections;
using Unity.Entities;
using Unity.Mathematics;

namespace Unity.Physics;

/// <summary>The most recent completed step's part query world, independent of engine query updates.</summary>
public struct EntityColliderWorld : IComponentData
{
    internal PhysicsWorldSingleton Snapshot;
    internal int EntityOrderVersion;
    internal bool IsCreated;

    /// <summary>
    /// Gets the completed step's snapshot for immediate use. Finish jobs that read it before the next physics step
    /// or structural change, and keep its collider blobs alive until then.
    /// </summary>
    public readonly bool TryGetSnapshot(EntityManager manager, out PhysicsWorldSingleton snapshot)
    {
        snapshot = default;
        if (!IsCreated || EntityOrderVersion != manager.EntityOrderVersion)
            return false;

        snapshot = Snapshot;
        return true;
    }
}

public struct EntityColliderHit
{
    public Entity Body;
    public Entity Shape;
    public ColliderKey Key;
    public double3 Position;
    public float3 Normal;
    public float Fraction;
}

/// <summary>Queries entity-owned shapes in the completed simulation world.</summary>
public static class EntityColliderQueries
{
    /// <summary>Gets the innermost authored entity on a compound path, or the body for an unowned shape.</summary>
    public static unsafe Entity ShapeOf(in RigidBody body, ColliderKey key)
    {
        Entity shape = body.Entity;
        var collider = (Collider*)body.Collider.GetUnsafePtr();
        while (collider != null && collider->Type == ColliderType.Compound
            && collider->GetChild(ref key, out ChildCollider child))
        {
            if (child.Entity != Entity.Null)
                shape = child.Entity;

            collider = child.Collider;
        }

        return shape;
    }

    public static bool CastRay(in PhysicsWorldSingleton world, double3 start, double3 end, uint layerMask,
        QueryInteraction interaction, Entity ignoredBody, out EntityColliderHit hit)
    {
        var collector = new ClosestEntityRay
        {
            Bodies = world.PhysicsWorld.Bodies,
            IgnoredBody = ignoredBody,
            Interaction = interaction,
            Limit = 1f,
        };
        var input = new RaycastInput
        {
            Start = (float3)start,
            End = (float3)end,
            Filter = LayerFilter(layerMask),
        };
        world.PhysicsWorld.CollisionWorld.CastRay(input, ref collector);
        hit = collector.Hit;
        return collector.NumHits != 0;
    }

    /// <summary>Appends one hit per authored shape. An unowned shape is identified by its body.</summary>
    public static bool OverlapSphere(in PhysicsWorldSingleton world, double3 center, float radius, uint layerMask,
        QueryInteraction interaction, Entity ignoredBody, ref NativeList<EntityColliderHit> hits)
    {
        using var seen = new NativeHashSet<Entity>(8, Allocator.Temp);
        var collector = new EntityOverlap
        {
            Bodies = world.PhysicsWorld.Bodies,
            IgnoredBody = ignoredBody,
            Hits = hits,
            Seen = seen,
            Interaction = interaction,
            MaxFraction = radius,
        };
        var input = new PointDistanceInput
        {
            Position = (float3)center,
            MaxDistance = radius,
            Filter = LayerFilter(layerMask),
        };
        world.PhysicsWorld.CollisionWorld.CalculateDistance(input, ref collector);
        return collector.NumHits != 0;
    }

    private static CollisionFilter LayerFilter(uint layerMask) =>
        new() { BelongsTo = uint.MaxValue, CollidesWith = layerMask };

    private static bool Accept(in RigidBody body, Entity ignoredBody, QueryInteraction interaction, Material material)
    {
        return body.EntityOwned && body.Entity != ignoredBody
            && ((interaction & QueryInteraction.IgnoreTriggers) == 0
                || material.CollisionResponse != CollisionResponsePolicy.RaiseTriggerEvents);
    }

    private struct ClosestEntityRay : ICollector<RaycastHit>
    {
        internal NativeArray<RigidBody> Bodies;
        internal Entity IgnoredBody;
        internal QueryInteraction Interaction;
        internal float Limit;
        internal EntityColliderHit Hit;

        public bool EarlyOutOnFirstHit => false;
        public float MaxFraction => Limit;
        public int NumHits { get; private set; }

        public bool AddHit(RaycastHit hit)
        {
            RigidBody body = Bodies[hit.RigidBodyIndex];
            if (hit.Fraction <= 0f || !Accept(in body, IgnoredBody, Interaction, hit.Material))
                return false;

            Entity shape = ShapeOf(in body, hit.ColliderKey);
            if (NumHits != 0 && hit.Fraction == Limit && shape.CompareTo(Hit.Shape) >= 0)
                return false;

            Limit = hit.Fraction;
            Hit = new EntityColliderHit
            {
                Body = body.Entity,
                Shape = shape,
                Key = hit.ColliderKey,
                Position = hit.Position,
                Normal = hit.SurfaceNormal,
                Fraction = hit.Fraction,
            };
            NumHits = 1;
            return true;
        }
    }

    private struct EntityOverlap : ICollector<DistanceHit>
    {
        internal NativeArray<RigidBody> Bodies;
        internal Entity IgnoredBody;
        internal QueryInteraction Interaction;
        internal NativeList<EntityColliderHit> Hits;
        internal NativeHashSet<Entity> Seen;

        public bool EarlyOutOnFirstHit => false;
        public float MaxFraction { get; internal set; }
        public int NumHits { get; private set; }

        public bool AddHit(DistanceHit hit)
        {
            RigidBody body = Bodies[hit.RigidBodyIndex];
            if (!Accept(in body, IgnoredBody, Interaction, hit.Material))
                return false;

            Entity shape = ShapeOf(in body, hit.ColliderKey);
            if (!Seen.Add(shape))
                return false;

            Hits.Add(new EntityColliderHit
            {
                Body = body.Entity,
                Shape = shape,
                Key = hit.ColliderKey,
                Position = hit.Position,
                Normal = hit.SurfaceNormal,
                Fraction = hit.Fraction,
            });
            NumHits++;
            return true;
        }
    }
}
