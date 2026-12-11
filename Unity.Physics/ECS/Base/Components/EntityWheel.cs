using Unity.Entities;
using Unity.Mathematics;

namespace Unity.Physics;

/// <summary>Suspension and drive settings on a wheel entity. Distances use the chassis's local axes.</summary>
public struct EntityWheel : IComponentData, IEnableableComponent
{
    public CollisionFilter Filter;
    public float3 Center;
    public float3 ForcePoint;
    public quaternion Orientation;
    public float Radius;
    public float Compression;
    public float Droop;
    public float Spring;
    public float Damper;
    public float SprungMass;
    public float Gravity;
    public float Inertia;
    public float Damping;
    public float MotorTorque;
    public float BrakeTorque;
    public float SteerAngle;
    public float LongitudinalGrip;
    public float LateralGrip;
    public EntityWheelControls Controls;
}

public struct EntityWheelControls
{
    public bool Enabled;
    public float Throttle;
    public float Brake;
    public float Steering;
    public float ThrottleResponse;
    public float BrakeResponse;
    public float SteeringResponse;
    public float MaximumDriveTorque;
    public float MaximumBrakeTorque;
    public float ParkingBrakeTorque;
    public float MaximumSteerAngle;
    public float MaximumSpin;
}

public struct EntityWheelMount
{
    public Entity Body;
    public Entity Vessel;
}

public struct EntityWheelState : IComponentData
{
    public ulong NativeCollider;
    public double3 Point;
    public float3 Normal;
    public float3 Forward;
    public float3 Sideways;
    public float Load;
    public float Jounce;
    public float Spin;
    public float Angle;
    public float ForwardSlip;
    public float SidewaysSlip;
    public float2 LocalVelocity;
    public float3 ContactVelocity;
    public float Throttle;
    public float Brake;
    public float Steering;
    public float SteerAngle;
    public bool Grounded;
}
