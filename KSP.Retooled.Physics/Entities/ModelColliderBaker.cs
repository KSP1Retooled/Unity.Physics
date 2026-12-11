using KSP.Retooled.Physics.Entities;
using KSP.Retooled.Physics.Interop;
using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Entities;
using Unity.Jobs;
using Unity.Mathematics;
using Unity.Physics;
using Unity.Physics.Collision.Colliders.Building;
using Unity.Physics.Collision.Filter.Groups;
using Unity.Physics.Store.Memory;
using Unity.Physics.Store.Shapes;
using Unity.Physics.Store.World;

namespace KSP.Retooled.Physics;

public struct ModelColliderSource
{
    public ulong ColliderId;
    public Entity Leaf;
}

public struct ModelColliderRange
{
    public int Start;
    public int Count;
    public RigidTransform WorldFromBody;
}

public struct ModelColliderBake
{
    public BlobAssetReference<Collider> Collider;
    public bool Success;
}

/// <summary>Copies the engine's configured model shapes into compounds for entity bodies.</summary>
public static unsafe class ModelColliderBaker
{
    /// <summary>
    /// Schedule one compound per range. Sync native transforms before calling and finish the jobs before
    /// editing or releasing any source colliders. The caller owns every returned blob.
    /// </summary>
    public static JobHandle Schedule(NativeArray<ModelColliderSource> sources, NativeArray<ModelColliderRange> ranges,
        NativeArray<ModelColliderBake> output)
    {
        return new BakeCompounds
        {
            Globals = NativeLibrary.RetooledPhysics_Globals(),
            Sources = sources,
            Ranges = ranges,
            Output = output,
        }.Schedule(ranges.Length, 4);
    }

    [BurstCompile]
    private struct BakeCompounds : IJobParallelFor
    {
        [NativeDisableUnsafePtrRestriction] internal StoreGlobals* Globals;
        [ReadOnly] internal NativeArray<ModelColliderSource> Sources;
        [ReadOnly] internal NativeArray<ModelColliderRange> Ranges;
        [WriteOnly] internal NativeArray<ModelColliderBake> Output;

        public void Execute(int index)
        {
            ModelColliderRange range = Ranges[index];
            if (range.Count == 0)
            {
                Output[index] = new ModelColliderBake { Success = true };
                return;
            }

            using var children = new NativeList<CompoundCollider.ColliderBlobInstance>(range.Count, Allocator.Temp);
            RigidTransform bodyFromWorld = math.inverse(range.WorldFromBody);
            for (int sourceIndex = range.Start; sourceIndex < range.Start + range.Count; sourceIndex++)
            {
                ModelColliderSource source = Sources[sourceIndex];
                Shape* shape = GroupTable.ShapeOfCollider(Globals, source.ColliderId);
                if (shape == null || shape->body == null || !ColliderBuilder.IsSupported(&shape->data))
                    break;

                var body = StoreRows.Hot(shape->body);
                var worldFromNativeBody = new RigidTransform(body->pose->Rotation, body->pose->Position);
                var nativeFromShape = new RigidTransform(shape->data.localRotation, shape->data.localPosition);
                RigidTransform worldFromShape = math.mul(worldFromNativeBody, nativeFromShape);
                if (shape->data.geometryType == StoreConstants.GeometryHeightField)
                    worldFromShape = math.mul(worldFromShape, ColliderBuilder.ShapeFromGrid(&shape->data));

                BlobAssetReference<Collider> geometry = ColliderBuilder.Create(&shape->data, float3.zero,
                    quaternion.identity, copyMaterial: true);
                if (!geometry.IsCreated)
                    break;

                children.Add(new CompoundCollider.ColliderBlobInstance
                {
                    Entity = source.Leaf,
                    CompoundFromChild = math.mul(bodyFromWorld, worldFromShape),
                    Collider = geometry,
                });
            }

            ModelColliderBake result = default;
            if (children.Length == range.Count)
            {
                result.Collider = CompoundCollider.Create(children.AsArray());
                result.Success = true;
            }

            for (int child = 0; child < children.Length; child++)
            {
                children[child].Collider.Dispose();
            }

            Output[index] = result;
        }
    }
}
