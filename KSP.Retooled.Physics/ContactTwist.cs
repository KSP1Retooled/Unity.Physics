using KSP.Retooled.Physics.Interop;
using UnityEngine;
using Unity.Physics.Collision.Filter.Groups;
using Unity.Physics.Store.Bodies;
using Unity.Physics.Store.Memory;
using Unity.Physics.Store.Shapes;
using Unity.Physics.Store.World;

namespace KSP.Retooled.Physics
{
    /// <summary>
    /// Tell the backend which bodies turn freely on what they touch.
    /// A contact resists spin about its normal with the whole of its friction, whatever the size of the patch, which
    /// PhysX does not do for a contact at one point. A light body that the game turns by setting its angular velocity
    /// on every step, such as a character standing on the ground or on a hull, loses most of that turn to it. A body
    /// that turns freely keeps its friction against sliding.
    /// Call on the main thread, outside simulation.
    /// </summary>
    public static unsafe class ContactTwist
    {
        /// <summary>Whether the methods of this class have an effect.</summary>
        public static bool Available => BackendHost.IsAttached;

        /// <summary>
        /// Set whether the contacts of the collider's body resist spin about their normals. They do until told
        /// otherwise, and a new body of the same Rigidbody does again.
        /// Return false if the backend is detached or the collider has no body in it yet.
        /// </summary>
        public static bool SetResisted(Collider collider, bool resisted)
        {
            if (collider == null || !Available)
            {
                return false;
            }

            StoreGlobals* globals = NativeLibrary.RetooledPhysics_Globals();
            Shape* shape = GroupTable.ShapeOf(globals, EntityId.ToULong(collider.GetEntityId()));
            if (shape == null || shape->body == null)
            {
                return false;
            }

            BodyData* row = StoreMemory.Row(shape->body);
            row->flags = resisted ? row->flags & ~BodyFlags.FreeTwist : row->flags | BodyFlags.FreeTwist;
            return true;
        }
    }
}
