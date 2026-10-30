// servo.hpp - the contract between the lidar code (lidar_scan3d.cpp) and the servo code.
// The servo code implements these five functions. Angles are the PAN angle in degrees, -90 .. +90,
// 0 = the servo's home position (straight ahead).
// servo_stub.cpp is a stand-in (no real servo) so the lidar side can be tested alone; the real
// Dynamixel version replaces it: same four functions, different .cpp file.
#pragma once

bool  servo_init();                 // open the port, enable torque; false = failed
bool  servo_move_to(float deg);     // move there and RETURN ONLY WHEN THE SERVO HAS STOPPED; false = failed
float servo_angle();                // the angle the servo is at now (read back from the servo)
bool  servo_sweep_to(float deg, float speed_dps);   // start moving towards deg at speed_dps degrees per second and
                                                    // RETURN AT ONCE (continuous scanning); false = failed.
                                                    // The next servo_move_to uses its normal speed again.
void  servo_close();                // disable torque, close the port
