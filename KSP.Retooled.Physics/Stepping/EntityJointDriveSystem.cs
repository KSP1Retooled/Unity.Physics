using Unity.Burst;
using Unity.Collections;
using Unity.Entities;
using Unity.Mathematics;
using Unity.Physics;
using Unity.Physics.Systems;

namespace KSP.Retooled.Physics.Stepping
{
    [BurstCompile]
    [UpdateInGroup(typeof(BeforePhysicsSystemGroup))]
    internal unsafe partial struct EntityJointDriveSystem : ISystem
    {
        public void OnCreate(ref SystemState state)
        {
            state.RequireForUpdate<EntityJointDrive>();
        }

        [BurstCompile]
        public void OnUpdate(ref SystemState state)
        {
            var stepper = StepEntryPoints.Current;
            if (stepper == null || !stepper->IncludeEntityBodies)
                return;

            float step = SystemAPI.Time.DeltaTime;
            if (step <= 0f)
                return;

            state.Dependency = new ApplyDrives { Step = step }.ScheduleParallel(state.Dependency);
            state.Dependency = new ReleaseDrives().ScheduleParallel(state.Dependency);
        }

        [BurstCompile]
        private partial struct ApplyDrives : IJobEntity
        {
            internal float Step;

            private void Execute(in EntityJointDrive drive, ref PhysicsJoint joint)
            {
                BodyFrame frameA = joint.BodyAFromJoint;
                BodyFrame frameB = joint.BodyBFromJoint;
                float impulse = drive.MaximumForce * Step;
                switch (drive.Mode)
                {
                    case EntityJointDriveMode.Position:
                        joint = PhysicsJoint.CreatePositionMotor(frameA, frameB, drive.Target, impulse,
                            drive.Frequency, drive.DampingRatio);
                        break;
                    case EntityJointDriveMode.Rotation:
                        joint = PhysicsJoint.CreateRotationalMotor(frameA, frameB, drive.Target, impulse,
                            drive.Frequency, drive.DampingRatio);
                        break;
                    case EntityJointDriveMode.AngularVelocity:
                        joint = PhysicsJoint.CreateAngularVelocityMotor(frameA, frameB, drive.Target, impulse,
                            drive.Frequency, drive.DampingRatio);
                        break;
                }
            }
        }

        /// <summary>Takes the force from the motors of drives that are disabled.</summary>
        [BurstCompile]
        [WithDisabled(typeof(EntityJointDrive))]
        private partial struct ReleaseDrives : IJobEntity
        {
            private static void Execute(ref PhysicsJoint joint)
            {
                FixedList512Bytes<Constraint> constraints = joint.GetConstraints();
                bool released = false;
                for (int i = 0; i < constraints.Length; i++)
                {
                    ref Constraint constraint = ref constraints.ElementAt(i);
                    if (constraint.IsNonMotorizedConstraint || constraint.MaxImpulse.x == 0f)
                        continue;

                    constraint.MaxImpulse = float3.zero;
                    released = true;
                }

                if (released)
                    joint.SetConstraints(constraints);
            }
        }
    }
}
