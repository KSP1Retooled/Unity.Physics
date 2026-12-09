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
        /// The widest gap in metres between the two anchors of an edge that still lets the edge lock. The solver keeps
        /// a locked part at its joint's rest pose. If an edge with a wider gap locked, the solver would move the part
        /// across the whole gap in one step. Far from the origin, the limit grows with the spacing of float positions.
        /// VesselIslandSolver.IsSeated has the details.
        /// </summary>
        internal const double LockLinearMisfit = 1e-3;

        /// <summary>
        /// The largest angle in radians that still lets an edge lock. The angle is measured between the child's
        /// orientation and the orientation that the child has at rest on its parent.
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
