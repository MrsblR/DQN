from controller import Supervisor
import numpy as np
import random
import math

# ============================================================
# ===================== Hiperparámetros ======================
# ============================================================

TIME_STEP = 64
GAMMA = 0.95  # factor de descuento

# Exploración ε-greedy
EPSILON = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995

# DQN
STATE_DIM = 5          # [s_left, s_front, s_right, s_corner, dist_norm]
N_ACTIONS = 3          # 0: FORWARD, 1: LEFT, 2: RIGHT
HIDDEN_UNITS = 32
LR = 0.001
BATCH_SIZE = 64
TARGET_UPDATE_EVERY = 400  # pasos entre copias a la target network

# Replay Memory
REPLAY_CAPACITY = 5000

# Movimiento e-puck
FWD_SPEED = 3.9
TURN_SPEED = 2.6

# Sensores (umbrales)
PROX_THR_FRONT = 120.0
PROX_THR_SIDE  = 110.0
CORNER_THR     = 230.0

# Meta / contacto
ROBOT_RADIUS     = 0.035   # radio aproximado del e-puck
CONTACT_MAX_DIST = 0.06    # distancia centro-centro para considerar contacto real

# Anti-atasco
STALL_WINDOW_STEPS = 140   # pasos sin mejorar distancia
UNSTICK_STEPS      = 25    # pasos de maniobra de escape
UNSTICK_TURN_SPEED = 3.0   # velocidad de giro al desatascar

# ============================================================
# ======================= Replay Memory ======================
# ============================================================

class ReplayMemory:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.pos = 0

    def push(self, s, a, r, s2, done):
        data = (s, a, r, s2, done)
        if len(self.buffer) < self.capacity:
            self.buffer.append(data)
        else:
            self.buffer[self.pos] = data
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s2, d = zip(*batch)
        return (np.array(s, dtype=np.float32),
                np.array(a, dtype=np.int64),
                np.array(r, dtype=np.float32),
                np.array(s2, dtype=np.float32),
                np.array(d, dtype=np.float32))

    def __len__(self):
        return len(self.buffer)

# ============================================================
# ======================= Red DQN (NumPy) ====================
# ============================================================

class DQN:
    def __init__(self, state_dim, n_actions, hidden_units):
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.hidden_units = hidden_units

        # Pesos de la red (online)
        self.W1 = 0.01 * np.random.randn(state_dim, hidden_units).astype(np.float32)
        self.b1 = np.zeros(hidden_units, dtype=np.float32)
        self.W2 = 0.01 * np.random.randn(hidden_units, n_actions).astype(np.float32)
        self.b2 = np.zeros(n_actions, dtype=np.float32)

    def forward(self, x):
        # x: (batch, state_dim)
        z1 = x @ self.W1 + self.b1
        h1 = np.maximum(0, z1)      # ReLU
        q  = h1 @ self.W2 + self.b2
        return q, h1, z1

    def predict(self, x):
        # Devuelve solo Q(s,·)
        return self.forward(x)[0]

    def copy_from(self, other):
        self.W1[:] = other.W1
        self.b1[:] = other.b1
        self.W2[:] = other.W2
        self.b2[:] = other.b2

# ============================================================
# =================== Inicialización Webots ==================
# ============================================================

robot = Supervisor()
dt = int(robot.getBasicTimeStep()) or TIME_STEP

left_motor  = robot.getDevice("left wheel motor")
right_motor = robot.getDevice("right wheel motor")
left_motor.setPosition(float("inf"))
right_motor.setPosition(float("inf"))

ps = [robot.getDevice(f"ps{i}") for i in range(8)]
for s in ps:
    s.enable(dt)

self_node   = robot.getSelf()
target_node = robot.getFromDef("TARGET")
if target_node is None:
    raise RuntimeError("El cubo rojo debe tener DEF=TARGET")

self_tr   = self_node.getField("translation")
target_tr = target_node.getField("translation")

# Bounding box de la meta (Box del boundingObject)
bo_node = target_node.getField("boundingObject").getSFNode()
sx, _, sz = bo_node.getField("size").getSFVec3f()
BOX_HALF_X = sx / 2.0
BOX_HALF_Z = sz / 2.0

# ============================================================
# ==================== Funciones de entorno ==================
# ============================================================

def get_robot_xz():
    x, _, z = self_tr.getSFVec3f()
    return x, z

def get_target_xz():
    x, _, z = target_tr.getSFVec3f()
    return x, z

def distance(x1, z1, x2, z2):
    return math.hypot(x2 - x1, z2 - z1)

def circle_aabb_contact(rx, rz, cx, cz, hx, hz, rr):
    """Círculo (robot) contra AABB (cubo)."""
    closest_x = min(max(rx, cx - hx), cx + hx)
    closest_z = min(max(rz, cz - hz), cz + hz)
    dx = rx - closest_x
    dz = rz - closest_z
    return (dx * dx + dz * dz) <= rr * rr

def sense():
    # lee sensores y devuelve estado discreto + valores crudos
    left_val  = ps[5].getValue() + ps[6].getValue()
    front_val = ps[0].getValue() + ps[7].getValue()
    right_val = ps[1].getValue() + ps[2].getValue()

    s_left   = 1 if left_val  > PROX_THR_SIDE  else 0
    s_front  = 1 if front_val > PROX_THR_FRONT else 0
    s_right  = 1 if right_val > PROX_THR_SIDE  else 0
    s_corner = 1 if (left_val > CORNER_THR and right_val > CORNER_THR) else 0

    disc_state = np.array([s_left, s_front, s_right, s_corner], dtype=np.float32)
    raw        = (left_val, front_val, right_val)
    return disc_state, raw

def build_state(disc_state, dist_norm):
    # vector de estado continuo para la red
    return np.array([disc_state[0],
                     disc_state[1],
                     disc_state[2],
                     disc_state[3],
                     dist_norm], dtype=np.float32)

def act(action, raw):
    # 0: FORWARD, 1: LEFT, 2: RIGHT
    if action == 0:   # FORWARD
        left_motor.setVelocity(FWD_SPEED)
        right_motor.setVelocity(FWD_SPEED)
    elif action == 1: # LEFT
        left_motor.setVelocity(-TURN_SPEED)
        right_motor.setVelocity(TURN_SPEED)
    elif action == 2: # RIGHT
        left_motor.setVelocity(TURN_SPEED)
        right_motor.setVelocity(-TURN_SPEED)

def compute_reward(next_disc, d_prev, d_now):
    s_left, s_front, s_right, s_corner = next_disc
    r = -0.01
    if s_front:  r -= 1.5
    if s_left or s_right: r -= 0.3
    if s_corner: r -= 1.0
    if d_now < d_prev:    r += 1.2   # premio por acercarse
    return r

# ============================================================
# ====================== Inicializar DQN ======================
# ============================================================

online_net = DQN(STATE_DIM, N_ACTIONS, HIDDEN_UNITS)
target_net = DQN(STATE_DIM, N_ACTIONS, HIDDEN_UNITS)
target_net.copy_from(online_net)

memory = ReplayMemory(REPLAY_CAPACITY)

step_count        = 0
goal_count        = 0
goal_contact_last = False   # estaba en contacto en el paso anterior

# variables anti-atasco
best_dist        = float("inf")
stall_steps      = 0
unstick_counter  = 0

# ============================================================
# ========================= Bucle main ========================
# ============================================================

while robot.step(dt) != -1:

    # ---------------- Estado actual -----------------
    disc, raw = sense()
    rx, rz = get_robot_xz()
    tx, tz = get_target_xz()
    d  = distance(rx, rz, tx, tz)
    dn = min(1.0, d / 0.5)         # normalización simple [0,1]

    s_vec = build_state(disc, dn).reshape(1, -1)

    # ---------------- Detección de atasco -----------------
    # Si la distancia mejora, reseteamos el contador de atasco
    if d < best_dist - 1e-4:
        best_dist = d
        stall_steps = 0
    else:
        stall_steps += 1

    # Si estamos en modo desatasco, ignoramos DQN y solo giramos fuerte
    if unstick_counter > 0:
        dir_sign = -1 if random.random() < 0.5 else 1
        left_motor.setVelocity(-dir_sign * UNSTICK_TURN_SPEED)
        right_motor.setVelocity(dir_sign * UNSTICK_TURN_SPEED)
        unstick_counter -= 1

        # avanzamos un step adicional y saltamos al siguiente ciclo
        robot.step(dt)
        goal_contact_last = False
        continue

    # Si llevamos muchos pasos sin mejorar distancia, activamos escape
    if stall_steps >= STALL_WINDOW_STEPS:
        unstick_counter = UNSTICK_STEPS
        stall_steps = 0
        # opcional: reforzar exploración cuando se atasca
        # EPSILON = min(1.0, EPSILON + 0.1)
        continue

    # ---------------- Política ε-greedy --------------
    if random.random() < EPSILON:
        action = random.randint(0, N_ACTIONS - 1)
    else:
        q_values = online_net.predict(s_vec)
        action = int(np.argmax(q_values))

    # Ejecutar acción
    act(action, raw)

    # Avanzar un step de simulación adicional
    robot.step(dt)

    # ---------------- Siguiente estado ----------------
    disc2, raw2 = sense()
    rx2, rz2 = get_robot_xz()
    d2  = distance(rx2, rz2, tx, tz)
    dn2 = min(1.0, d2 / 0.5)
    s2_vec = build_state(disc2, dn2).reshape(1, -1)

    # ---------------- Recompensa base -----------------
    r = compute_reward(disc2, d, d2)

    # ---------------- Meta alcanzada (primer contacto) -------
    done = False
    dist_center = distance(rx2, rz2, tx, tz)
    contact_now = (dist_center < CONTACT_MAX_DIST) and \
                  circle_aabb_contact(rx2, rz2, tx, tz,
                                      BOX_HALF_X, BOX_HALF_Z, ROBOT_RADIUS)

    # Solo contamos cuando pasamos de "no contacto" -> "contacto"
    if contact_now and not goal_contact_last:
        r += 20.0
        done = True
        goal_count += 1
        print(f"\nMeta alcanzada! Total: {goal_count}\n")

        # reset de métricas de atasco
        best_dist   = float("inf")
        stall_steps = 0

        # Pausa de 1 segundo para ver al robot en la meta
        left_motor.setVelocity(0.0)
        right_motor.setVelocity(0.0)
        for _ in range(int(1000 // dt)):
            robot.step(dt)

    goal_contact_last = contact_now

    # ---------------- Guardar transición -------------
    memory.push(s_vec[0], action, r, s2_vec[0], done)

    # ---------------- Entrenar DQN -------------------
    if len(memory) >= BATCH_SIZE:
        S, A, R, S2, D = memory.sample(BATCH_SIZE)

        # Q(s,·) de la red online
        q_pred_all, h1, z1 = online_net.forward(S)        # (B, A)
        q_pred = q_pred_all[np.arange(BATCH_SIZE), A]     # (B,)

        # Target: y = r + gamma * max_a' Q_target(s',a') * (1 - done)
        q_next_all, _, _ = target_net.forward(S2)
        q_next_max = np.max(q_next_all, axis=1)
        y = R + GAMMA * q_next_max * (1.0 - D)

        # dL/dq_pred = 2*(q_pred - y)/B
        grad_q = 2.0 * (q_pred - y) / BATCH_SIZE
        dQ_all = np.zeros_like(q_pred_all)
        dQ_all[np.arange(BATCH_SIZE), A] = grad_q

        # Backprop capa 2
        dW2 = h1.T @ dQ_all
        db2 = dQ_all.sum(axis=0)

        # Gradiente sobre h1 y z1 (ReLU)
        dh1 = dQ_all @ online_net.W2.T
        dz1 = dh1 * (z1 > 0)

        # Backprop capa 1
        dW1 = S.T @ dz1
        db1 = dz1.sum(axis=0)

        # Actualización de pesos (SGD)
        online_net.W1 -= LR * dW1
        online_net.b1 -= LR * db1
        online_net.W2 -= LR * dW2
        online_net.b2 -= LR * db2

    # ---------------- Actualizar target ---------------
    step_count += 1
    if step_count % TARGET_UPDATE_EVERY == 0:
        target_net.copy_from(online_net)
        print("Target network actualizada.")

    # ---------------- Decaimiento de ε ----------------
    if EPSILON > EPSILON_MIN:
        EPSILON *= EPSILON_DECAY
