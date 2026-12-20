import pybullet as p
import pybullet_data
import time
import numpy as np
import random
import csv
from datetime import datetime

import creature
import genome

import argparse
import os


def parse_args():
    parser = argparse.ArgumentParser(description="Evolve creatures that climb a mountain in PyBullet.")
    parser.add_argument("--pop-size", type=int, default=10, help="creatures per generation (default 10)")
    parser.add_argument("--gene-count", type=int, default=3, help="genes per new creature (default 3)")
    parser.add_argument("--mutation-rate", type=float, default=0.1, help="point mutation rate (default 0.1)")
    parser.add_argument("--generations", type=int, default=20, help="number of generations (default 20)")
    parser.add_argument("--iterations", type=int, default=2400, help="simulation steps per creature, 240 = 1 s (default 2400)")
    parser.add_argument("--terrain", default="mountain.urdf",
                        help="terrain URDF in shapes/: mountain.urdf, mountain_with_cubes.urdf or gaussian_pyramid.urdf")
    parser.add_argument("--headless", action="store_true", help="run without the 3D window, as fast as possible")
    parser.add_argument("--seed", type=int, default=None, help="random seed for repeatable runs")
    parser.add_argument("--log-dir", default="logs", help="folder for the per-run CSV log (default logs/)")
    return parser.parse_args()


args = parse_args()
POP_SIZE = args.pop_size
GENE_COUNT = args.gene_count
MUTATION_RATE = args.mutation_rate
GENERATIONS = args.generations
ITERATIONS = args.iterations
if args.seed is not None:
    random.seed(args.seed)
    np.random.seed(args.seed)

# LOG FILE SETUP
os.makedirs(args.log_dir, exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_filename = os.path.join(
    args.log_dir, f"log_pop{POP_SIZE}_gene{GENE_COUNT}_mut{MUTATION_RATE}_gen{GENERATIONS}_{timestamp}.csv"
)

with open(log_filename, "w", newline="") as log_file:
    writer = csv.writer(log_file)
    writer.writerow(["Generation", "Individual", "Fitness", "GenomeLength", "MutationRate", "PopulationSize"])

# PYBULLET SETUP
p.connect(p.DIRECT if args.headless else p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
if not args.headless:
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    p.resetDebugVisualizerCamera(
        cameraDistance=20,
        cameraYaw=45,
        cameraPitch=-45,
        cameraTargetPosition=[0, 0, 0]
    )

# === Arena setup ===
def make_arena(arena_size=20, wall_height=1):
    wall_thickness = 0.5

    # Yellow Floor
    floor_collision = p.createCollisionShape(
        p.GEOM_BOX, halfExtents=[arena_size / 2, arena_size / 2, wall_thickness]
    )
    floor_visual = p.createVisualShape(
        p.GEOM_BOX, halfExtents=[arena_size / 2, arena_size / 2, wall_thickness],
        rgbaColor=[1, 1, 0, 1]
    )
    p.createMultiBody(0, floor_collision, floor_visual, [0, 0, -wall_thickness])

    # Side Walls (X-axis)
    wall_collision_x = p.createCollisionShape(
        p.GEOM_BOX, halfExtents=[arena_size / 2, wall_thickness / 2, wall_height / 2]
    )
    wall_visual_x = p.createVisualShape(
        p.GEOM_BOX, halfExtents=[arena_size / 2, wall_thickness / 2, wall_height / 2],
        rgbaColor=[0.7, 0.7, 0.7, 1]
    )
    p.createMultiBody(0, wall_collision_x, wall_visual_x, [0, arena_size / 2, wall_height / 2])
    p.createMultiBody(0, wall_collision_x, wall_visual_x, [0, -arena_size / 2, wall_height / 2])

    # Side Walls (Y-axis)
    wall_collision_y = p.createCollisionShape(
        p.GEOM_BOX, halfExtents=[wall_thickness / 2, arena_size / 2, wall_height / 2]
    )
    wall_visual_y = p.createVisualShape(
        p.GEOM_BOX, halfExtents=[wall_thickness / 2, arena_size / 2, wall_height / 2],
        rgbaColor=[0.7, 0.7, 0.7, 1]
    )
    p.createMultiBody(0, wall_collision_y, wall_visual_y, [arena_size / 2, 0, wall_height / 2])
    p.createMultiBody(0, wall_collision_y, wall_visual_y, [-arena_size / 2, 0, wall_height / 2])

    # Grid Lines (manual, only visible in the GUI)
    if args.headless:
        return
    grid_color = [0.7, 0.7, 0.7]
    for x in range(-arena_size // 2, arena_size // 2 + 1):
        p.addUserDebugLine([x, -arena_size / 2, 0], [x, arena_size / 2, 0], grid_color, 0.2)
    for y in range(-arena_size // 2, arena_size // 2 + 1):
        p.addUserDebugLine([-arena_size / 2, y, 0], [arena_size / 2, y, 0], grid_color, 0.2)

# === Simulation Function ===
def mario_run_creature(cr, iterations=2400):
    p.resetSimulation()
    p.setGravity(0, 0, -10)

    make_arena()

    # Load mountain
    mountain_position = (0, 0, -1)
    mountain_orientation = p.getQuaternionFromEuler((0, 0, 0))
    p.setAdditionalSearchPath("shapes/")
    p.loadURDF(args.terrain, mountain_position, mountain_orientation, useFixedBase=1)

    # Load creature
    with open("temp.urdf", "w") as f:
        f.write(cr.to_xml())

    cid = p.loadURDF("temp.urdf", [0, 0, 6], [0, 0, 0, 1])
    motors = cr.get_motors()
    num_joints = p.getNumJoints(cid)

    for step in range(iterations):
        p.stepSimulation()
        if not args.headless:
            time.sleep(1.0 / 240.0)
        if step % 24 == 0:
            for jid in range(min(num_joints, len(motors))):
                p.setJointMotorControl2(
                    cid, jid, controlMode=p.VELOCITY_CONTROL,
                    targetVelocity=motors[jid].get_output(), force=5
                )
        pos, _ = p.getBasePositionAndOrientation(cid)
        cr.update_position(pos)

    return cr.get_distance_travelled()

# === GA Helpers ===
def mario_get_fitness_map(fits):
    total = sum(fits)
    return [sum(fits[:i+1]) for i in range(len(fits))], total

def mario_select_parent(fitmap, total):
    r = random.uniform(0, total)
    for i, val in enumerate(fitmap):
        if r <= val:
            return i
    return len(fitmap) - 1

def mario_crossover(dna1, dna2):
    x1 = random.randint(0, len(dna1)-1)
    x2 = random.randint(0, len(dna2)-1)
    new_dna = np.concatenate((dna1[x1:], dna2[x2:]))
    return new_dna[:len(dna1)]

def mario_mutate(dna):
    return genome.Genome.point_mutate(dna, rate=MUTATION_RATE, amount=0.25)

# === GA Main Loop ===
population = [creature.Creature(gene_count=GENE_COUNT) for _ in range(POP_SIZE)]

for generation in range(GENERATIONS):
    print(f"\n--- Generation {generation} ---")
    fitnesses = []

    with open(log_filename, "a", newline="") as log_file:
        writer = csv.writer(log_file)

        for i, cr in enumerate(population):
            fitness = mario_run_creature(cr, ITERATIONS)
            fitnesses.append(fitness)
            genome_length = len(cr.get_expanded_links())
            writer.writerow([generation, i, round(fitness, 3), genome_length, MUTATION_RATE, POP_SIZE])
            print(f"Individual {i}: Fitness = {round(fitness, 3)}")

    fitmap, total = mario_get_fitness_map(fitnesses)

    new_population = []
    for _ in range(POP_SIZE):
        p1 = population[mario_select_parent(fitmap, total)]
        p2 = population[mario_select_parent(fitmap, total)]
        new_dna = mario_crossover(p1.dna, p2.dna)
        new_dna = mario_mutate(new_dna)
        child = creature.Creature(1)
        child.update_dna(new_dna)
        new_population.append(child)

    # Elitism
    best_index = np.argmax(fitnesses)
    best_creature = population[best_index]
    elite = creature.Creature(1)
    elite.update_dna(best_creature.dna)
    new_population[0] = elite

    population = new_population

# Save the best creature of the final generation so it can be replayed with
#   python realtime_from_csv.py logs/<name>_best.csv
best_csv = log_filename.replace(".csv", "_best.csv")
genome.Genome.to_csv(best_creature.dna, best_csv)
print(f"\nBest fitness in final generation: {round(max(fitnesses), 3)}")
print(f"Log written to {log_filename}")
print(f"Best creature saved to {best_csv}")
p.disconnect()
