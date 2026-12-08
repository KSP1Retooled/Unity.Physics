using Unity.Burst;

namespace Unity.Physics.Configuration
{
    /// <summary>
    /// Settings for the vessels that the compiler builds from joints between moving parts.
    /// </summary>
    internal static class VesselSwitches
    {
        private readonly struct MinimumPartsKey { }

        private static readonly SharedStatic<int> MinimumPartsShared = SharedStatic<int>.GetOrCreate<MinimumPartsKey>();

        /// <summary>
        /// Default minimum vessel size: two parts, so any eligible joined craft can use the vessel solver.
        /// </summary>
        internal const int DefaultMinimumParts = 2;

        /// <summary>
        /// Steps to retain a removed edge or closure as a tombstone; see CompileVesselsJob.
        /// </summary>
        internal const int TombstoneSteps = 10;

        /// <summary>
        /// The widest gap in metres between an edge's two anchors at which the edge may be locked. A locked part is
        /// carried at its joint's rest pose, so locking an edge that is further out would move the part by that much in
        /// one step. Far from the origin the limit grows with the spacing of float positions, see
        /// VesselIslandSolver.IsSeated.
        /// </summary>
        internal const double LockLinearMisfit = 1e-3;

        /// <summary>
        /// The largest angle in radians between a child's orientation and its rest orientation on its parent at which
        /// the edge may be locked.
        /// </summary>
        internal const double LockAngularMisfit = 1e-3;

        /// <summary>
        /// Minimum parts needed to compile a vessel. Smaller crafts keep Unity Physics joints.
        /// Values below one restore the default. RETOOLED_VESSEL_MIN_PARTS sets the starting value.
        /// Changes take effect on the next vessel compilation.
        /// </summary>
        internal static int MinimumParts
        {
            get => MinimumPartsShared.Data > 0 ? MinimumPartsShared.Data : DefaultMinimumParts;
            set => MinimumPartsShared.Data = value;
        }

        private struct StrutExperimentKey { }

        private static readonly SharedStatic<int> StrutExperimentShared = SharedStatic<int>.GetOrCreate<StrutExperimentKey>();

        /// <summary>Use 1 to skip strut solves, or 2 to skip only the deferred solve at the end of a step.</summary>
        internal static int StrutExperiment
        {
            get => StrutExperimentShared.Data;
            set => StrutExperimentShared.Data = value;
        }
    }
}
