import numpy as np
def forward_kinematics(theta1, theta2, theta3, h=0.5, l1=1.0, l2=0.8):
    # 1. Shoulder: top of the post
    shoulder = np.array([0.0, 0.0, h])
    
    # 2. Elbow: side view first, then the top view
    r_elbow = l1 * np.cos(theta2)
    elbow = np.array([r_elbow * np.cos(theta1), r_elbow * np.sin(theta1), h + l1 * np.sin(theta2)])
    
    # 3. Tip: same steps, with link 2 at angle theta2 + theta3
    r_tip = l1*np.cos(theta2)+l2 * np.cos(theta2 + theta3)
    tip= np.array([r_tip * np.cos(theta1), r_tip * np.sin(theta1), h + l1 * np.sin(theta2) + l2 * np.sin(theta2 + theta3)])
    
    return shoulder, elbow, tip

def inverse_kinematics(x, y, z, h=0.5, l1=1.0, l2=0.8):
    # Step 1: base angle (top view)
    theta1 = np.arctan2(y, x)

    # Step 2: flatten to 2D
    r = np.hypot(x, y)
    s = z - h

    # Step 3: elbow angle (law of cosines)
    c3 = (r**2 + s**2 - l1**2 - l2**2) / (2 * l1 * l2)
    if c3 < -1 or c3 > 1:
        raise ValueError("Target is out of reach")
    theta3 = np.arccos(c3)

    # Step 4: shoulder angle
    theta2 = np.arctan2(s, r) - np.arctan2(l2 * np.sin(theta3), l1 + l2 * np.cos(theta3))

    return theta1, theta2, theta3


if __name__ == "__main__":
    angles = inverse_kinematics(1.0, 0.5, 1.2)
    print("angles:", angles)
    shoulder, elbow, tip = forward_kinematics(*angles)
    print("tip:", tip)