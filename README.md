Follow the movement of a hole along a polymer chain with energetic disorder. Run the file 'animator.py'.

Inputs can be set in the file 'parameters.py'. Width of DoS represents disorder. Set mean of energy levels and extent of electronic coupling between monomers.

File 'simulator.py' has functions to calculate energy states of the chain according to Anderson localisation, and their delocalisation. The chain is populated by a hole at the center monomer at time t= 0. For t >0, probability (Pr) of each state being occupied by a hole is updated according to the master equation.

Running 'animator.py' creates a gif that shows progress of diffusion of hole in the chain. DoS of the states is plotted alongside, showing the extent of states which are populated.

