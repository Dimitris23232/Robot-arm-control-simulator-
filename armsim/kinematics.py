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

if __name__ == "__main__":
    print(forward_kinematics(np.pi/2,0,0))