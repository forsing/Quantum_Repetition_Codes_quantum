# Quantum_Repetition_Codes V2 



# =====================================================================
# Quantum_Repetition_Codes_V2.py
# =====================================================================
#
# IBM QUANTUM REPETITION CODES
#
# QUANTUM PREDICTIVE CORE
#
# Quantum Recurrent Memory
# Quantum Collision Learning
# Coherent History Encoding
# Five-Qubit Syndrome Extraction
# Quantum Recovery
# Born Probability Distribution
# Exact Cardinality Normalization
# Exact Global MAP
#
# NO CLASSICAL ML PREDICTORS
# NO CLASSICAL REGRESSION
# NO ADAM
# NO RIDGE
# NO L-BFGS-B
# NO RANDOM SAMPLING
#
# LOTO 7/39
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro
# 16 GB RAM
#
# Lokalna simulacija kvantnih kola.
# Bez izvrsavanja na fizickom kvantnom racunaru.
#
# =====================================================================


import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import random
import math
import hashlib
import itertools
import heapq
import re

from pathlib import Path
from dataclasses import dataclass

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.quantum_info import Operator
from qiskit.quantum_info import DensityMatrix
from qiskit.quantum_info import partial_trace


# =====================================================================
# REPRODUKTIVNOST
# =====================================================================

random.seed(39)
np.random.seed(39)


# =====================================================================
# CSV FAJLOVI
# =====================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_2992.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_plus_1748.csv"),
)



# =====================================================================
# KONFIGURACIJA
# =====================================================================

N_NUMBERS = 39
DRAW_SIZE = 7

MAX_CONSECUTIVE = 4

MEMORY_QUBITS = 3
MEMORY_DIMENSION = 2 ** MEMORY_QUBITS

COLLISION_QUBITS = 4
RECOVERY_QUBITS = 5

N_CONTEXTS = 2
N_SYNDROMES = 4

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15

MIN_ROWS = 150

PROBABILITY_EPS = 1.0e-12

TRACE_TOLERANCE = 1.0e-9

DETAILS = False
RUN_INTERNAL_CHECKS = True

LINE = "=" * 66

NUMBER_INDICES = np.arange(
    N_NUMBERS,
    dtype=np.int64
)


# =====================================================================
# KONFIGURACIJE KVANTNE MEMORIJE
# =====================================================================

@dataclass(frozen=True)
class QuantumConfiguration:

    coupling: float

    phase_scale: float

    readout_angle: float


CONFIGURATIONS = (

    QuantumConfiguration(
        0.055,
        0.45,
        0.55
    ),

    QuantumConfiguration(
        0.080,
        0.65,
        0.55
    ),

    QuantumConfiguration(
        0.115,
        0.85,
        0.55
    ),

    QuantumConfiguration(
        0.155,
        1.00,
        0.55
    ),

    QuantumConfiguration(
        0.210,
        1.15,
        0.55
    ),

)


# =====================================================================
# POMOCNE FUNKCIJE
# =====================================================================

def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def resolve_files():

    if all(
        path.is_file()
        for path in FILES
    ):

        return FILES

    if all(
        path.is_file()
        for path in ALTERNATIVE_FILES
    ):

        return ALTERNATIVE_FILES

    missing = [

        str(path)

        for path in FILES

        if not path.is_file()

    ]

    raise FileNotFoundError(

        "Nije pronadjena kompletna grupa CSV fajlova: "

        + " | ".join(missing)

    )


def format_combination(combination):

    return " ".join(

        f"{int(number):02d}"

        for number in combination

    )


def make_signature(*arrays):

    digest = hashlib.sha256()

    for array in arrays:

        value = np.ascontiguousarray(array)

        digest.update(

            str(value.shape).encode("ascii")

        )

        digest.update(

            value.tobytes()

        )

    return digest.hexdigest()


def safe_probability(values):

    return np.clip(

        values,

        PROBABILITY_EPS,

        1.0 - PROBABILITY_EPS

    )


def maximum_run(combination):

    values = sorted(

        int(number)

        for number in combination

    )

    if not values:

        return 0

    longest = 1
    current = 1

    for previous, value in zip(

        values[:-1],

        values[1:]

    ):

        if value == previous + 1:

            current += 1

        else:

            current = 1

        longest = max(

            longest,

            current

        )

    return longest


def validate_combination(combination):

    require(

        len(combination) == DRAW_SIZE,

        "NEXT nema sedam brojeva."

    )

    require(

        len(set(combination)) == DRAW_SIZE,

        "NEXT sadrzi duplikate."

    )

    require(

        all(

            1 <= number <= N_NUMBERS

            for number in combination

        ),

        "NEXT ima broj izvan intervala 1-39."

    )

    require(

        maximum_run(combination) <= MAX_CONSECUTIVE,

        "NEXT ima vise od cetiri uzastopna broja."

    )


# =====================================================================
# UCITAVANJE CSV PODATAKA
# =====================================================================

def load_csv(path):

    rows = []

    with path.open(

        "r",

        encoding="utf-8-sig",

        newline=""

    ) as handle:

        for line_number, raw in enumerate(

            handle,

            1

        ):

            line = raw.strip()

            if not line:

                continue

            line = line.replace('"', "")

            parts = [

                item

                for item in re.split(

                    r"[,;\s|]+",

                    line

                )

                if item

            ]

            if len(parts) != DRAW_SIZE:

                raise ValueError(

                    f"{path.name}, red {line_number}: "

                    f"ocekujem sedam brojeva, dobijeno {len(parts)}."

                )

            try:

                values = tuple(

                    int(item)

                    for item in parts

                )

            except ValueError as error:

                raise ValueError(

                    f"{path.name}, red {line_number}: "

                    "neispravan ceo broj."

                ) from error

            if len(set(values)) != DRAW_SIZE:

                raise ValueError(

                    f"{path.name}, red {line_number}: "

                    "duplirani brojevi."

                )

            if min(values) < 1 or max(values) > N_NUMBERS:

                raise ValueError(

                    f"{path.name}, red {line_number}: "

                    "broj izvan intervala 1-39."

                )

            rows.append(

                tuple(sorted(values))

            )

    require(

        len(rows) >= MIN_ROWS,

        f"{path.name}: nedovoljno istorijskih kola."

    )

    return np.asarray(

        rows,

        dtype=np.int16

    )


def encode_draws(draws):

    encoded = np.zeros(

        (len(draws), N_NUMBERS),

        dtype=np.uint8

    )

    encoded[

        np.arange(len(draws))[:, None],

        draws - 1

    ] = 1

    require(

        np.all(

            encoded.sum(axis=1) == DRAW_SIZE

        ),

        "Neispravno binarno kodiranje."

    )

    return encoded


# =====================================================================
# KVANTNA MEMORIJA
# =====================================================================
#
# Svaki broj ima dve memorije.
#
# Memorija 0:
#
#     prelazi nakon odsustva broja.
#
# Memorija 1:
#
#     prelazi nakon prisustva broja.
#
# Svaka memorija ima tri kubita.
#
# Ukupno:
#
#     39 * 2 = 78 memorija
#
# Dimenzija jedne matrice gustine:
#
#     8 x 8
#
# Memorije se simuliraju zasebno.
#
# Ne konstruisemo jednu eksponencijalnu matricu
# za sve memorije zajedno.
#
# =====================================================================


# =====================================================================
# POCETNO LOGICKO STANJE
# =====================================================================
#
# |0_L> = |000>
# |1_L> = |111>
#
# Pocetna memorija:
#
#     (|000> + |111>) / sqrt(2)
#
# Ovo je pocetno kvantno stanje pre ucenja.
#
# Istorijske interakcije menjaju stanje memorije.
#
# =====================================================================

def initial_memory_density():

    circuit = QuantumCircuit(

        MEMORY_QUBITS

    )

    circuit.h(0)

    circuit.cx(0, 1)

    circuit.cx(0, 2)

    state = Statevector.from_instruction(

        circuit

    )

    amplitudes = np.asarray(

        state.data,

        dtype=np.complex128

    )

    density = np.outer(

        amplitudes,

        amplitudes.conj()

    )

    require(

        abs(

            np.trace(density).real - 1.0

        ) < 1.0e-12,

        "Pocetna memorija nije normalizovana."

    )

    return density


# =====================================================================
# QUANTUM COLLISION CHANNEL
# =====================================================================
#
# Memorija:
#
#     q0, q1, q2
#
# Istorijski rezultat:
#
#     q3
#
# Pomocni kubit se priprema u stanju:
#
#     |0> ako se broj nije pojavio
#     |1> ako se broj pojavio
#
# Interakcija:
#
# U_exchange =
#
#     exp[-i theta (XX + YY) / 2]
#
# Qiskit implementacija:
#
#     RXX(theta)
#     RYY(theta)
#
# Interakcija prenosi deo kvantnog stanja pomocnog
# kubita na memorijske kubite.
#
# Razliciti intenziteti daju tri dinamicke skale.
#
# Posle interakcije uklanjamo pomocni kubit
# parcijalnim tragom.
#
# =====================================================================

class QuantumCollisionChannel:

    def __init__(

        self,

        configuration

    ):

        self.configuration = configuration

        self.kraus = {}

        self.circuits = {}

        for context in range(N_CONTEXTS):

            circuit = self.build_circuit(

                context

            )

            self.circuits[context] = circuit

            unitary = np.asarray(

                Operator(circuit).data,

                dtype=np.complex128

            )

            require(

                unitary.shape == (16, 16),

                "Neispravna dimenzija interakcije."

            )

            identity = (

                unitary.conj().T @

                unitary

            )

            require(

                np.allclose(

                    identity,

                    np.eye(16),

                    atol=1.0e-10,

                    rtol=0.0

                ),

                "Interakcija memorije nije unitarna."

            )

            for observed in (0, 1):

                operators = self.extract_kraus(

                    unitary,

                    observed

                )

                self.kraus[

                    (context, observed)

                ] = operators

    def build_circuit(

        self,

        context

    ):

        configuration = self.configuration

        coupling = configuration.coupling

        phase_scale = configuration.phase_scale

        circuit = QuantumCircuit(

            COLLISION_QUBITS

        )

        # Razlicite brzine razmene informacija.

        interaction_angles = (

            coupling,

            coupling * 0.67,

            coupling * 0.39

        )

        # Faze zavise od memorijskog konteksta.

        orientation = (

            1.0 if context == 0

            else -1.0

        )

        phase = (

            phase_scale *

            coupling ** 2

        )

        circuit.rz(

            orientation * phase,

            0

        )

        circuit.rz(

            -0.73 * orientation * phase,

            1

        )

        circuit.rz(

            1.31 * orientation * phase,

            2

        )

        # Koherentna interakcija pomocnog kubita
        # sa sve tri memorijske komponente.

        for qubit, angle in enumerate(

            interaction_angles

        ):

            circuit.rxx(

                float(angle),

                qubit,

                3

            )

            circuit.ryy(

                float(angle),

                qubit,

                3

            )

        # Interakcije izmedju memorijskih kubita.

        circuit.rzz(

            0.71 * phase,

            0,

            1

        )

        circuit.rzz(

            -0.59 * phase,

            1,

            2

        )

        # Nekomutirajuce rotacije memorije.

        circuit.rx(

            0.37 * phase,

            0

        )

        circuit.ry(

            -0.29 * phase,

            1

        )

        circuit.rx(

            0.19 * phase,

            2

        )

        return circuit

    def extract_kraus(

        self,

        unitary,

        observed

    ):

        # Qiskit little-endian.
        #
        # q3 je najvisi bit.
        #
        # Ulazna vrednost pomocnog kubita
        # odredjuje blok kolona.
        #
        # Izlazna vrednost pomocnog kubita
        # odredjuje blok redova.

        start = observed * MEMORY_DIMENSION

        stop = start + MEMORY_DIMENSION

        first = unitary[

            0:MEMORY_DIMENSION,

            start:stop

        ].copy()

        second = unitary[

            MEMORY_DIMENSION:2 * MEMORY_DIMENSION,

            start:stop

        ].copy()

        completeness = (

            first.conj().T @ first +

            second.conj().T @ second

        )

        require(

            np.allclose(

                completeness,

                np.eye(MEMORY_DIMENSION),

                atol=1.0e-10,

                rtol=0.0

            ),

            "Kraus operatori ne cuvaju ukupan trag."

        )

        return (

            first,

            second

        )

    def evolve_batch(

        self,

        density,

        context,

        observed

    ):

        operators = self.kraus[

            (int(context), int(observed))

        ]

        first, second = operators

        result = (

            first @ density @ first.conj().T +

            second @ density @ second.conj().T

        )

        # Sinhronizacija numerickih gresaka
        # hermitske simetrije.

        result = 0.5 * (

            result +

            result.conj().swapaxes(-1, -2)

        )

        traces = np.trace(

            result,

            axis1=-2,

            axis2=-1

        ).real

        require(

            np.all(np.isfinite(traces)) and

            np.all(traces > 0.0),

            "Neispravan trag kvantne memorije."

        )

        require(

            np.max(

                np.abs(traces - 1.0)

            ) < TRACE_TOLERANCE,

            "Kvantni kanal ne cuva normalizaciju."

        )

        result /= traces[

            ...,

            None,

            None

        ]

        return result


# =====================================================================
# QUANTUM REPETITION RECOVERY
# =====================================================================
#
# q0, q1, q2:
#
#     memorijski kubiti
#
# q3:
#
#     s0 = q0 XOR q1
#
# q4:
#
#     s1 = q1 XOR q2
#
# SINDROMI:
#
#     00 = nema neslaganja
#     01 = razlikuje se q0
#     10 = razlikuje se q2
#     11 = razlikuje se q1
#
# Svaki sindrom kontrolise odgovarajucu X korekciju.
#
# Nakon korekcije dekodiramo logicki kubit.
#
# Zavrsna RY rotacija omogucava da relativne faze
# i koherencija ucestvuju u Bornovoj verovatnoci.
#
# =====================================================================

class QuantumRecovery:

    def __init__(

        self,

        readout_angle

    ):

        self.readout_angle = float(

            readout_angle

        )

        self.corrected_circuit = (

            self.build_circuit(

                corrected=True

            )

        )

        self.uncorrected_circuit = (

            self.build_circuit(

                corrected=False

            )

        )

        self.corrected_effect = (

            self.build_logical_effect(

                self.corrected_circuit

            )

        )

        self.uncorrected_effect = (

            self.build_logical_effect(

                self.uncorrected_circuit

            )

        )

        self.syndrome_effects = (

            self.build_syndrome_effects()

        )

    def extract_syndrome(

        self,

        circuit

    ):

        circuit.cx(0, 3)

        circuit.cx(1, 3)

        circuit.cx(1, 4)

        circuit.cx(2, 4)

    def apply_correction(

        self,

        circuit,

        syndrome,

        target

    ):

        first = syndrome & 1

        second = (

            syndrome >> 1

        ) & 1

        if first == 0:

            circuit.x(3)

        if second == 0:

            circuit.x(4)

        circuit.ccx(

            3,

            4,

            target

        )

        if second == 0:

            circuit.x(4)

        if first == 0:

            circuit.x(3)

    def build_circuit(

        self,

        corrected

    ):

        circuit = QuantumCircuit(

            RECOVERY_QUBITS

        )

        self.extract_syndrome(

            circuit

        )

        if corrected:

            # Sindrom 01:
            # greska na prvom memorijskom kubitu.

            self.apply_correction(

                circuit,

                syndrome=1,

                target=0

            )

            # Sindrom 10:
            # greska na trecem memorijskom kubitu.

            self.apply_correction(

                circuit,

                syndrome=2,

                target=2

            )

            # Sindrom 11:
            # greska na drugom memorijskom kubitu.

            self.apply_correction(

                circuit,

                syndrome=3,

                target=1

            )

        # Dekodiranje repetition koda.

        circuit.cx(0, 1)

        circuit.cx(0, 2)

        # Logicka merna baza.

        circuit.ry(

            self.readout_angle,

            0

        )

        return circuit

    def build_logical_effect(

        self,

        circuit

    ):

        unitary = np.asarray(

            Operator(circuit).data,

            dtype=np.complex128

        )

        # Pomocni kubiti q3 i q4 pocinju u |00>.
        #
        # Prvih osam kolona opisuje sve moguce
        # ulaze trokubitske memorije.

        active = unitary[

            :,

            :MEMORY_DIMENSION

        ]

        # Logicki izlaz q0 = 1.
        #
        # Qiskit little-endian daje neparne indekse.

        detected = active[

            1::2,

            :

        ]

        effect = (

            detected.conj().T @

            detected

        )

        require(

            np.allclose(

                effect,

                effect.conj().T,

                atol=1.0e-11,

                rtol=0.0

            ),

            "Merni operator nije hermitski."

        )

        eigenvalues = np.linalg.eigvalsh(

            effect

        )

        require(

            eigenvalues.min() >= -1.0e-10 and

            eigenvalues.max() <= 1.0 + 1.0e-10,

            "Merni operator nije validan POVM efekat."

        )

        return effect

    def build_syndrome_effects(self):

        circuit = QuantumCircuit(

            RECOVERY_QUBITS

        )

        self.extract_syndrome(

            circuit

        )

        unitary = np.asarray(

            Operator(circuit).data,

            dtype=np.complex128

        )

        active = unitary[

            :,

            :MEMORY_DIMENSION

        ]

        effects = []

        for syndrome in range(N_SYNDROMES):

            start = (

                syndrome *

                MEMORY_DIMENSION

            )

            stop = (

                start +

                MEMORY_DIMENSION

            )

            detected = active[

                start:stop,

                :

            ]

            effect = (

                detected.conj().T @

                detected

            )

            effects.append(

                effect

            )

        effects = np.asarray(

            effects,

            dtype=np.complex128

        )

        require(

            np.allclose(

                effects.sum(axis=0),

                np.eye(MEMORY_DIMENSION),

                atol=1.0e-10,

                rtol=0.0

            ),

            "Sindromski operatori nisu kompletni."

        )

        return effects

    def measure(

        self,

        density,

        corrected=True

    ):

        if corrected:

            effect = self.corrected_effect

        else:

            effect = self.uncorrected_effect

        # Bornovo pravilo za matricu gustine:
        #
        #     P(1) = Tr(rho E)
        #
        # E je izracunat direktno iz Qiskit kola.

        values = np.einsum(

            "...ij,ji->...",

            density,

            effect

        )

        require(

            np.max(

                np.abs(values.imag)

            ) < 1.0e-9,

            "Kvantna verovatnoca ima imaginarnu komponentu."

        )

        probabilities = values.real

        require(

            np.all(np.isfinite(probabilities)),

            "Kvantna predikcija nije konacna."

        )

        require(

            np.all(probabilities >= -1.0e-9) and

            np.all(probabilities <= 1.0 + 1.0e-9),

            "Bornova verovatnoca izvan granica."

        )

        return safe_probability(

            probabilities

        )

    def syndrome_probabilities(

        self,

        density

    ):

        values = np.einsum(

            "...ij,sji->...s",

            density,

            self.syndrome_effects

        )

        require(

            np.max(

                np.abs(values.imag)

            ) < 1.0e-9,

            "Sindrom ima imaginarnu verovatnocu."

        )

        values = values.real

        require(

            np.allclose(

                values.sum(axis=-1),

                1.0,

                atol=1.0e-9,

                rtol=0.0

            ),

            "Suma verovatnoca sindroma nije jedan."

        )

        require(

            np.all(values >= -1.0e-9),

            "Negativna sindromska verovatnoca."

        )

        return np.maximum(

            values,

            0.0

        )


# =====================================================================
# KVANTNA REKURENTNA MEMORIJA
# =====================================================================
#
# Nema klasicnih prediktora.
#
# Nema treniranja regresionih koeficijenata.
#
# Istorijska informacija ostaje u matricama gustine.
#
# Za svaki poznati prelaz:
#
#     1. Izaberi memoriju prema prethodnom rezultatu.
#     2. Ocitaj kvantnu predikciju.
#     3. Tek tada uvedi stvarni naredni rezultat.
#     4. Izvrsi kvantnu interakciju.
#     5. Odbaci pomocni kubit parcijalnim tragom.
#
# =====================================================================

class QuantumRecurrentMemory:

    def __init__(

        self,

        configuration

    ):

        self.configuration = configuration

        self.channel = QuantumCollisionChannel(

            configuration

        )

        self.recovery = QuantumRecovery(

            configuration.readout_angle

        )

        initial = initial_memory_density()

        self.memory = np.broadcast_to(

            initial,

            (

                N_CONTEXTS,

                N_NUMBERS,

                MEMORY_DIMENSION,

                MEMORY_DIMENSION

            )

        ).copy()

        self.updates = 0

    def selected_density(

        self,

        previous_draw

    ):

        context = np.asarray(

            previous_draw,

            dtype=np.int64

        )

        require(

            context.shape == (N_NUMBERS,),

            "Pogresna dimenzija istorijskog kola."

        )

        require(

            np.all(

                (context == 0) |

                (context == 1)

            ),

            "Istorijski kontekst nije binaran."

        )

        return self.memory[

            context,

            NUMBER_INDICES

        ]

    def predict(

        self,

        previous_draw,

        corrected=True

    ):

        density = self.selected_density(

            previous_draw

        )

        return self.recovery.measure(

            density,

            corrected=corrected

        )

    def syndrome_probabilities(

        self,

        previous_draw

    ):

        density = self.selected_density(

            previous_draw

        )

        return self.recovery.syndrome_probabilities(

            density

        )

    def update(

        self,

        previous_draw,

        observed_draw

    ):

        previous_draw = np.asarray(

            previous_draw,

            dtype=np.uint8

        )

        observed_draw = np.asarray(

            observed_draw,

            dtype=np.uint8

        )

        for context in (0, 1):

            for observed in (0, 1):

                mask = (

                    (previous_draw == context) &

                    (observed_draw == observed)

                )

                indices = np.flatnonzero(

                    mask

                )

                if indices.size == 0:

                    continue

                density = self.memory[

                    context,

                    indices

                ]

                updated = self.channel.evolve_batch(

                    density,

                    context,

                    observed

                )

                self.memory[

                    context,

                    indices

                ] = updated

        self.updates += 1

    def validate_memory(self):

        traces = np.trace(

            self.memory,

            axis1=-2,

            axis2=-1

        )

        require(

            np.allclose(

                traces,

                1.0,

                atol=1.0e-9,

                rtol=0.0

            ),

            "Memorija nema jedinicni trag."

        )

        require(

            np.allclose(

                self.memory,

                self.memory.conj().swapaxes(

                    -1,

                    -2

                ),

                atol=1.0e-9,

                rtol=0.0

            ),

            "Memorija nije hermitska."

        )

        eigenvalues = np.linalg.eigvalsh(

            self.memory

        )

        require(

            float(eigenvalues.min()) >= -1.0e-8,

            "Memorija nije pozitivno semidefinitna."

        )

    def coherence(self):

        diagonal = np.diagonal(

            self.memory,

            axis1=-2,

            axis2=-1

        )

        total = np.sum(

            np.abs(self.memory),

            axis=(-2, -1)

        )

        diagonal_total = np.sum(

            np.abs(diagonal),

            axis=-1

        )

        return total - diagonal_total


# =====================================================================
# HRONOLOSKO KVANTNO UCENJE
# =====================================================================

@dataclass
class QuantumSequence:

    corrected: np.ndarray

    uncorrected: np.ndarray

    model: QuantumRecurrentMemory


def run_quantum_sequence(

    encoded,

    configuration,

    start_scoring,

    stop_transition,

    include_reference=False

):

    transition_count = len(encoded) - 1

    require(

        0 <= start_scoring < stop_transition <= transition_count,

        "Neispravne granice kvantnog ucenja."

    )

    model = QuantumRecurrentMemory(

        configuration

    )

    sample_count = (

        stop_transition -

        start_scoring

    )

    corrected = np.empty(

        (sample_count, N_NUMBERS),

        dtype=np.float64

    )

    if include_reference:

        uncorrected = np.empty_like(

            corrected

        )

    else:

        uncorrected = None

    for transition in range(

        stop_transition

    ):

        previous_draw = encoded[

            transition

        ]

        if transition >= start_scoring:

            destination = (

                transition -

                start_scoring

            )

            # Predikcija se formira pre koriscenja
            # stvarnog narednog rezultata.

            corrected[destination] = model.predict(

                previous_draw,

                corrected=True

            )

            if include_reference:

                uncorrected[destination] = model.predict(

                    previous_draw,

                    corrected=False

                )

        # Stvarni rezultat ulazi u memoriju
        # tek nakon formiranja predikcije.

        observed_draw = encoded[

            transition + 1

        ]

        model.update(

            previous_draw,

            observed_draw

        )

    require(

        model.updates == stop_transition,

        "Nisu obradjeni svi istorijski prelazi."

    )

    model.validate_memory()

    return QuantumSequence(

        corrected=corrected,

        uncorrected=uncorrected,

        model=model

    )


# =====================================================================
# BORNOVA RASPODELA SA TACNO SEDAM BROJEVA
# =====================================================================
#
# Qiskit daje verovatnocu p_i za svaki logicki odgovor.
#
# Zajednicka raspodela pre uslovljavanja je proizvod
# rezultata odvojenih memorijskih sistema.
#
# Nakon uslovljavanja na tacno sedam:
#
# P(S) =
#
#     proizvod(p_i / (1-p_i))
#     -----------------------
#          e_7(odds)
#
# e_7 je elementarni simetricni polinom stepena sedam.
#
# Racunamo ga u logaritamskom prostoru.
#
# =====================================================================

def quantum_log_odds(probabilities):

    p = safe_probability(

        probabilities

    )

    return (

        np.log(p) -

        np.log1p(-p)

    )


def log_partition(

    log_odds,

    cardinality

):

    log_odds = np.asarray(

        log_odds,

        dtype=np.float64

    )

    if log_odds.ndim == 1:

        log_odds = log_odds[None, :]

    batch, width = log_odds.shape

    require(

        0 <= cardinality <= width,

        "Pogresan kardinalitet."

    )

    coefficients = np.full(

        (batch, cardinality + 1),

        -np.inf,

        dtype=np.float64

    )

    coefficients[:, 0] = 0.0

    for position in range(width):

        upper = min(

            position + 1,

            cardinality

        )

        if upper == 0:

            continue

        coefficients[

            :,

            1:upper + 1

        ] = np.logaddexp(

            coefficients[

                :,

                1:upper + 1

            ],

            (

                coefficients[

                    :,

                    :upper

                ]

                +

                log_odds[

                    :,

                    position,

                    None

                ]

            )

        )

    result = coefficients[

        :,

        cardinality

    ]

    require(

        np.all(np.isfinite(result)),

        "Logaritamska normalizacija nije konacna."

    )

    return result


# =====================================================================
# NEGATIVE LOG LIKELIHOOD
# =====================================================================

def conditional_nll(

    probabilities,

    targets,

    cardinality=DRAW_SIZE

):

    probabilities = np.asarray(

        probabilities,

        dtype=np.float64

    )

    targets = np.asarray(

        targets,

        dtype=np.float64

    )

    require(

        probabilities.shape == targets.shape,

        "Predikcije i ciljevi nisu poravnati."

    )

    require(

        np.all(

            targets.sum(axis=1) == cardinality

        ),

        "Ciljna kombinacija ima pogresnu velicinu."

    )

    log_odds = quantum_log_odds(

        probabilities

    )

    normalization = log_partition(

        log_odds,

        cardinality

    )

    log_numerator = np.sum(

        targets * log_odds,

        axis=1

    )

    log_probability = (

        log_numerator -

        normalization

    )

    require(

        np.all(log_probability <= 1.0e-8),

        "Verovatnoca kombinacije veca je od jedan."

    )

    result = -float(

        np.mean(log_probability)

    )

    require(

        math.isfinite(result),

        "NLL nije konacan."

    )

    return result


# =====================================================================
# EGZAKTNE USLOVNE MARGINE
# =====================================================================

def conditional_marginals(

    probabilities,

    cardinality=DRAW_SIZE

):

    probabilities = np.asarray(

        probabilities,

        dtype=np.float64

    )

    width = len(probabilities)

    require(

        1 <= cardinality <= width,

        "Neispravan kardinalitet margina."

    )

    log_odds = quantum_log_odds(

        probabilities

    )

    denominator = float(

        log_partition(

            log_odds,

            cardinality

        )[0]

    )

    result = np.empty(

        width,

        dtype=np.float64

    )

    for index in range(width):

        remaining = np.concatenate(

            (

                log_odds[:index],

                log_odds[index + 1:]

            )

        )

        excluded = float(

            log_partition(

                remaining,

                cardinality - 1

            )[0]

        )

        result[index] = math.exp(

            log_odds[index] +

            excluded -

            denominator

        )

    require(

        abs(

            float(result.sum()) -

            cardinality

        ) < 1.0e-7,

        "Zbir uslovnih margina nije sedam."

    )

    require(

        np.all(result >= 0.0) and

        np.all(result <= 1.0 + 1.0e-9),

        "Uslovna margina izvan granica."

    )

    return result


# =====================================================================
# HRONOLOSKA VALIDACIJA KVANTNE DINAMIKE
# =====================================================================
#
# Ovde se ne trenira klasican prediktor.
#
# Poredimo unapred definisane intenzitete
# kvantne memorijske interakcije.
#
# Svaka konfiguracija uci istu istoriju
# nezavisnim kvantnim kanalima.
#
# =====================================================================

def select_configuration(

    encoded,

    train_end,

    validation_end

):

    validation_targets = encoded[

        train_end + 1:

        validation_end + 1

    ]

    best_configuration = None

    best_nll = math.inf

    scores = []

    for configuration in CONFIGURATIONS:

        sequence = run_quantum_sequence(

            encoded,

            configuration,

            start_scoring=train_end,

            stop_transition=validation_end,

            include_reference=False

        )

        nll = conditional_nll(

            sequence.corrected,

            validation_targets

        )

        scores.append(

            (

                configuration,

                nll

            )

        )

        if nll < best_nll:

            best_nll = nll

            best_configuration = configuration

    require(

        best_configuration is not None,

        "Validacija nije izabrala kvantnu konfiguraciju."

    )

    return (

        best_configuration,

        best_nll,

        scores

    )


# =====================================================================
# EXACT GLOBAL MAP
# =====================================================================
#
# Kvantne Bornove verovatnoce daju logaritamske odnose.
#
# Za fiksni kardinalitet normalizacija je ista
# za svaku sedmorku.
#
# Maksimum pronalazimo prioritetnom pretragom
# prostora podskupova.
#
# Ako neki kandidat sadrzi zabranjeni niz,
# prostor se egzaktno deli na disjunktne grane.
#
# Ne generisemo slucajne sedmorke.
# Ne zamenjujemo brojeve posle optimizacije.
#
# =====================================================================

@dataclass
class MAPSolution:

    mask: int

    combination: tuple

    score: float

    expanded_nodes: int


def mask_to_combination(

    mask,

    width

):

    return tuple(

        index + 1

        for index in range(width)

        if mask & (1 << index)

    )


def first_forbidden_run(

    mask,

    width,

    maximum_allowed

):

    length = maximum_allowed + 1

    template = (

        (1 << length) - 1

    )

    for start in range(

        width - length + 1

    ):

        current = (

            template << start

        )

        if mask & current == current:

            return current

    return 0


def solve_restricted_subset(

    log_odds,

    ordering,

    cardinality,

    forced_yes,

    forced_no

):

    width = len(log_odds)

    if forced_yes & forced_no:

        return None

    selected_count = forced_yes.bit_count()

    if selected_count > cardinality:

        return None

    if width - forced_no.bit_count() < cardinality:

        return None

    mask = forced_yes

    needed = (

        cardinality -

        selected_count

    )

    forbidden = (

        forced_yes |

        forced_no

    )

    if needed > 0:

        for index in ordering:

            bit = 1 << int(index)

            if forbidden & bit:

                continue

            mask |= bit

            needed -= 1

            if needed == 0:

                break

    if needed != 0:

        return None

    indices = [

        index

        for index in range(width)

        if mask & (1 << index)

    ]

    score = math.fsum(

        float(log_odds[index])

        for index in indices

    )

    return (

        float(score),

        int(mask)

    )


def exact_global_map(

    log_odds,

    cardinality,

    maximum_allowed

):

    log_odds = np.asarray(

        log_odds,

        dtype=np.float64

    )

    width = len(log_odds)

    require(

        np.all(np.isfinite(log_odds)),

        "Neispravni MAP ulazi."

    )

    require(

        0 <= cardinality <= width,

        "Pogresna velicina MAP kombinacije."

    )

    ordering = np.argsort(

        -log_odds,

        kind="stable"

    )

    root = solve_restricted_subset(

        log_odds,

        ordering,

        cardinality,

        forced_yes=0,

        forced_no=0

    )

    require(

        root is not None,

        "Ne postoji pocetni MAP kandidat."

    )

    queue = []

    serial = itertools.count()

    heapq.heappush(

        queue,

        (

            -root[0],

            next(serial),

            0,

            0,

            root[1]

        )

    )

    expanded = 0

    while queue:

        (

            negative_score,

            _,

            forced_yes,

            forced_no,

            mask

        ) = heapq.heappop(

            queue

        )

        expanded += 1

        conflict = first_forbidden_run(

            mask,

            width,

            maximum_allowed

        )

        if conflict == 0:

            combination = mask_to_combination(

                mask,

                width

            )

            require(

                len(combination) == cardinality,

                "MAP ima pogresan broj clanova."

            )

            return MAPSolution(

                mask=mask,

                combination=combination,

                score=-float(negative_score),

                expanded_nodes=expanded

            )

        free_conflict = (

            conflict &

            ~forced_yes

        )

        if free_conflict == 0:

            continue

        prefix_yes = forced_yes

        remaining = free_conflict

        while remaining:

            bit = (

                remaining &

                -remaining

            )

            remaining ^= bit

            child_yes = prefix_yes

            child_no = forced_no | bit

            child = solve_restricted_subset(

                log_odds,

                ordering,

                cardinality,

                child_yes,

                child_no

            )

            if child is not None:

                child_score, child_mask = child

                heapq.heappush(

                    queue,

                    (

                        -child_score,

                        next(serial),

                        child_yes,

                        child_no,

                        child_mask

                    )

                )

            prefix_yes |= bit

    raise RuntimeError(

        "Nema dozvoljene MAP kombinacije."

    )


# =====================================================================
# NEXT PREDIKCIJA
# =====================================================================

@dataclass
class NextPrediction:

    combination: tuple

    probabilities: np.ndarray

    marginals: np.ndarray

    syndrome_masses: np.ndarray

    log_probability: float

    probability: float

    log_partition_value: float

    expanded_nodes: int


def predict_next(

    model,

    last_draw

):

    quantum_probabilities = model.predict(

        last_draw,

        corrected=True

    )

    require(

        quantum_probabilities.shape == (N_NUMBERS,),

        "NEXT nema 39 kvantnih verovatnoca."

    )

    syndrome_masses = model.syndrome_probabilities(

        last_draw

    )

    marginals = conditional_marginals(

        quantum_probabilities,

        DRAW_SIZE

    )

    log_odds = quantum_log_odds(

        quantum_probabilities

    )

    normalizer = float(

        log_partition(

            log_odds,

            DRAW_SIZE

        )[0]

    )

    solution = exact_global_map(

        log_odds,

        DRAW_SIZE,

        MAX_CONSECUTIVE

    )

    validate_combination(

        solution.combination

    )

    indices = np.asarray(

        solution.combination,

        dtype=np.int64

    ) - 1

    direct_score = math.fsum(

        float(log_odds[index])

        for index in indices

    )

    require(

        abs(

            direct_score -

            solution.score

        ) < 1.0e-9,

        "MAP se ne slaze sa direktnim proracunom."

    )

    log_probability = (

        direct_score -

        normalizer

    )

    require(

        log_probability <= 1.0e-9,

        "NEXT verovatnoca veca je od jedan."

    )

    probability = math.exp(

        log_probability

    )

    require(

        0.0 < probability <= 1.0,

        "Neispravna NEXT verovatnoca."

    )

    return NextPrediction(

        combination=solution.combination,

        probabilities=quantum_probabilities.copy(),

        marginals=marginals,

        syndrome_masses=syndrome_masses,

        log_probability=log_probability,

        probability=probability,

        log_partition_value=normalizer,

        expanded_nodes=solution.expanded_nodes

    )


# =====================================================================
# INTERNA PROVERA REPETITION KODA
# =====================================================================

def check_repetition_recovery():

    recovery = QuantumRecovery(

        readout_angle=0.0

    )

    for basis in range(8):

        bits = [

            (basis >> index) & 1

            for index in range(3)

        ]

        majority = int(

            sum(bits) >= 2

        )

        density = np.zeros(

            (8, 8),

            dtype=np.complex128

        )

        density[basis, basis] = 1.0

        corrected = float(

            recovery.measure(

                density,

                corrected=True

            )

        )

        uncorrected = float(

            recovery.measure(

                density,

                corrected=False

            )

        )

        require(

            abs(

                corrected -

                majority

            ) < 1.0e-9,

            "Repetition korekcija baznog stanja nije ispravna."

        )

        require(

            abs(

                uncorrected -

                bits[0]

            ) < 1.0e-9,

            "Nekorigovani izlaz nije ispravan."

        )

        syndrome = (

            (bits[0] ^ bits[1]) +

            2 * (bits[1] ^ bits[2])

        )

        masses = recovery.syndrome_probabilities(

            density

        )

        require(

            abs(

                float(masses[syndrome]) - 1.0

            ) < 1.0e-10,

            "Pogresna detekcija sindroma."

        )


# =====================================================================
# PROVERA KOREKCIJE JEDNE X GRESKE
# =====================================================================

def check_single_bit_flip():

    recovery = QuantumRecovery(

        readout_angle=0.0

    )

    for theta, phi in (

        (0.17, 0.39),

        (0.81, 1.27),

        (1.71, -0.74),

        (2.26, 2.31)

    ):

        reference = QuantumCircuit(1)

        reference.ry(

            theta,

            0

        )

        reference.rz(

            phi,

            0

        )

        expected = np.asarray(

            Statevector.from_instruction(

                reference

            ).data,

            dtype=np.complex128

        )

        expected_density = np.outer(

            expected,

            expected.conj()

        )

        for error in (

            None,

            0,

            1,

            2

        ):

            circuit = QuantumCircuit(

                RECOVERY_QUBITS

            )

            circuit.ry(

                theta,

                0

            )

            circuit.rz(

                phi,

                0

            )

            circuit.cx(0, 1)

            circuit.cx(0, 2)

            if error is not None:

                circuit.x(

                    error

                )

            circuit.compose(

                recovery.corrected_circuit,

                inplace=True

            )

            state = Statevector.from_instruction(

                circuit

            )

            reduced = partial_trace(

                state,

                [1, 2, 3, 4]

            )

            require(

                np.allclose(

                    reduced.data,

                    expected_density,

                    atol=1.0e-10,

                    rtol=0.0

                ),

                "Kvantna korekcija nije obnovila logicko stanje."

            )


# =====================================================================
# PROVERA KVANTNOG KANALA
# =====================================================================

def check_collision_channel():

    for configuration in CONFIGURATIONS:

        channel = QuantumCollisionChannel(

            configuration

        )

        initial = initial_memory_density()

        for context in (0, 1):

            for observed in (0, 1):

                calculated = channel.evolve_batch(

                    initial,

                    context,

                    observed

                )

                circuit = QuantumCircuit(

                    COLLISION_QUBITS

                )

                circuit.h(0)

                circuit.cx(0, 1)

                circuit.cx(0, 2)

                if observed == 1:

                    circuit.x(3)

                circuit.compose(

                    channel.circuits[context],

                    inplace=True

                )

                state = Statevector.from_instruction(

                    circuit

                )

                direct = partial_trace(

                    state,

                    [3]

                )

                require(

                    np.allclose(

                        calculated,

                        direct.data,

                        atol=1.0e-10,

                        rtol=0.0

                    ),

                    "Kraus dinamika se ne slaze sa Qiskit kolom."

                )

                eigenvalues = np.linalg.eigvalsh(

                    calculated

                )

                require(

                    eigenvalues.min() >= -1.0e-10,

                    "Kvantni kanal daje nevalidnu matricu gustine."

                )


# =====================================================================
# PROVERA QISKIT MERNOG OPERATORA
# =====================================================================

def check_quantum_measurement():

    recovery = QuantumRecovery(

        readout_angle=0.55

    )

    preparation = QuantumCircuit(

        MEMORY_QUBITS

    )

    preparation.ry(

        0.73,

        0

    )

    preparation.rx(

        1.17,

        1

    )

    preparation.ry(

        -0.42,

        2

    )

    preparation.cx(0, 1)

    preparation.cx(1, 2)

    preparation.rz(

        0.81,

        0

    )

    state = Statevector.from_instruction(

        preparation

    )

    density = np.asarray(

        DensityMatrix(state).data,

        dtype=np.complex128

    )

    for corrected in (

        True,

        False

    ):

        measured = float(

            recovery.measure(

                density,

                corrected=corrected

            )

        )

        circuit = QuantumCircuit(

            RECOVERY_QUBITS

        )

        circuit.compose(

            preparation,

            qubits=[0, 1, 2],

            inplace=True

        )

        if corrected:

            recovery_circuit = (

                recovery.corrected_circuit

            )

        else:

            recovery_circuit = (

                recovery.uncorrected_circuit

            )

        circuit.compose(

            recovery_circuit,

            inplace=True

        )

        output = Statevector.from_instruction(

            circuit

        )

        amplitudes = np.asarray(

            output.data,

            dtype=np.complex128

        )

        direct = float(

            np.sum(

                np.abs(

                    amplitudes[1::2]

                ) ** 2

            )

        )

        require(

            abs(

                measured -

                direct

            ) < 1.0e-10,

            "Merni operator se ne slaze sa Qiskit amplitudama."

        )


# =====================================================================
# PROVERA UTICAJA KOHERENCIJE
# =====================================================================

def check_coherence():

    recovery = QuantumRecovery(

        readout_angle=0.55

    )

    coherent = initial_memory_density()

    dephased = np.diag(

        np.diag(coherent)

    )

    first = float(

        recovery.measure(

            coherent,

            corrected=True

        )

    )

    second = float(

        recovery.measure(

            dephased,

            corrected=True

        )

    )

    require(

        abs(first - second) > 1.0e-6,

        "Izlaz ne reaguje na kvantnu koherenciju."

    )


# =====================================================================
# PROVERA UTICAJA ISTORIJSKIH REZULTATA
# =====================================================================

def check_memory_response():

    configuration = CONFIGURATIONS[2]

    first = QuantumRecurrentMemory(

        configuration

    )

    second = QuantumRecurrentMemory(

        configuration

    )

    previous = np.zeros(

        N_NUMBERS,

        dtype=np.uint8

    )

    previous[:7] = 1

    observed_a = np.zeros(

        N_NUMBERS,

        dtype=np.uint8

    )

    observed_b = np.zeros_like(

        observed_a

    )

    observed_a[:7] = 1

    observed_b[7:14] = 1

    for _ in range(20):

        first.update(

            previous,

            observed_a

        )

        second.update(

            previous,

            observed_b

        )

    first.validate_memory()

    second.validate_memory()

    first_prediction = first.predict(

        previous

    )

    second_prediction = second.predict(

        previous

    )

    require(

        np.max(

            np.abs(

                first_prediction -

                second_prediction

            )

        ) > 1.0e-8,

        "Kvantna memorija ignorise istorijske rezultate."

    )


# =====================================================================
# PROVERA HRONOLOGIJE
# =====================================================================

def check_temporal_causality():

    encoded = np.zeros(

        (32, N_NUMBERS),

        dtype=np.uint8

    )

    for row in range(len(encoded)):

        indices = (

            np.arange(DRAW_SIZE) +

            3 * row

        ) % N_NUMBERS

        encoded[row, indices] = 1

    modified = encoded.copy()

    modified[17:] = np.roll(

        modified[17:],

        shift=5,

        axis=1

    )

    configuration = CONFIGURATIONS[1]

    original = run_quantum_sequence(

        encoded,

        configuration,

        start_scoring=0,

        stop_transition=31

    )

    changed = run_quantum_sequence(

        modified,

        configuration,

        start_scoring=0,

        stop_transition=31

    )

    require(

        np.allclose(

            original.corrected[:17],

            changed.corrected[:17],

            atol=1.0e-12,

            rtol=0.0

        ),

        "Buduci rezultat utice na raniju kvantnu predikciju."

    )


# =====================================================================
# PROVERA EGZAKTNE NORMALIZACIJE
# =====================================================================

def check_normalization():

    probabilities = np.array(

        [

            0.04,

            0.28,

            0.18,

            0.37,

            0.09,

            0.61,

            0.19,

            0.33,

            0.15,

            0.26

        ],

        dtype=np.float64

    )

    cardinality = 4

    log_odds = quantum_log_odds(

        probabilities

    )

    calculated = float(

        log_partition(

            log_odds,

            cardinality

        )[0]

    )

    direct = 0.0

    direct_marginals = np.zeros(

        len(probabilities),

        dtype=np.float64

    )

    for combination in itertools.combinations(

        range(len(probabilities)),

        cardinality

    ):

        indices = np.asarray(

            combination,

            dtype=np.int64

        )

        mass = math.exp(

            float(

                log_odds[indices].sum()

            )

        )

        direct += mass

        direct_marginals[indices] += mass

    direct_marginals /= direct

    require(

        abs(

            math.exp(calculated) -

            direct

        ) < 1.0e-10,

        "Normalizacija se ne slaze sa enumeracijom."

    )

    calculated_marginals = conditional_marginals(

        probabilities,

        cardinality

    )

    require(

        np.allclose(

            direct_marginals,

            calculated_marginals,

            atol=1.0e-10,

            rtol=0.0

        ),

        "Uslovne margine se ne slazu sa enumeracijom."

    )


# =====================================================================
# PROVERA GLOBALNOG MAP MAKSIMUMA
# =====================================================================

def check_global_map():

    log_odds = np.array(

        [

            2.18,

            2.09,

            2.37,

            2.41,

            2.12,

            1.87,

            0.53,

            0.78,

            1.01,

            0.91,

            0.48,

            -0.25

        ],

        dtype=np.float64

    )

    cardinality = 7

    solution = exact_global_map(

        log_odds,

        cardinality,

        4

    )

    brute_best = -math.inf

    brute_combination = None

    for combination in itertools.combinations(

        range(1, len(log_odds) + 1),

        cardinality

    ):

        if maximum_run(combination) > 4:

            continue

        indices = np.asarray(

            combination,

            dtype=np.int64

        ) - 1

        score = math.fsum(

            float(log_odds[index])

            for index in indices

        )

        if score > brute_best:

            brute_best = score

            brute_combination = combination

    require(

        brute_combination is not None,

        "Kontrolna enumeracija nema maksimum."

    )

    require(

        abs(

            solution.score -

            brute_best

        ) < 1.0e-10,

        "Globalni MAP se ne slaze sa enumeracijom."

    )

    require(

        maximum_run(

            solution.combination

        ) <= 4,

        "MAP nije postovao ogranicenje uzastopnih brojeva."

    )


# =====================================================================
# PROVERA GRANICNIH SLUCAJEVA
# =====================================================================

def check_boundary_cases():

    equal_log_odds = np.zeros(

        N_NUMBERS,

        dtype=np.float64

    )

    calculated = float(

        log_partition(

            equal_log_odds,

            DRAW_SIZE

        )[0]

    )

    expected = math.log(

        math.comb(

            N_NUMBERS,

            DRAW_SIZE

        )

    )

    require(

        abs(

            calculated -

            expected

        ) < 1.0e-10,

        "Pogresan kombinatorni granicni slucaj."

    )

    empty = float(

        log_partition(

            equal_log_odds,

            0

        )[0]

    )

    full = float(

        log_partition(

            equal_log_odds,

            N_NUMBERS

        )[0]

    )

    require(

        abs(empty) < 1.0e-12,

        "Neispravan nulti kardinalitet."

    )

    require(

        abs(full) < 1.0e-12,

        "Neispravan puni kardinalitet."

    )


# =====================================================================
# SVE INTERNE PROVERE
# =====================================================================

def run_internal_checks():

    check_repetition_recovery()

    check_single_bit_flip()

    check_collision_channel()

    check_quantum_measurement()

    check_coherence()

    check_memory_response()

    check_temporal_causality()

    check_normalization()

    check_global_map()

    check_boundary_cases()


# =====================================================================
# REZULTATI
# =====================================================================

@dataclass
class DatasetResult:

    path: Path

    validation_nll: float

    test_nll: float

    uncorrected_nll: float

    configuration: QuantumConfiguration

    prediction: NextPrediction

    data_signature: str

    memory_signature: str


# =====================================================================
# OBRADA JEDNOG CSV FAJLA
# =====================================================================

def process_dataset(path):

    print()

    print(

        path.name,

        flush=True

    )

    draws = load_csv(

        path

    )

    encoded = encode_draws(

        draws

    )

    transition_count = (

        len(encoded) - 1

    )

    train_end = int(

        transition_count *

        TRAIN_FRACTION

    )

    validation_end = int(

        transition_count *

        (

            TRAIN_FRACTION +

            VALIDATION_FRACTION

        )

    )

    require(

        0 < train_end < validation_end < transition_count,

        "Pogresna hronoloska podela."

    )

    # =============================================================
    # 1. HRONOLOSKA VALIDACIJA
    # =============================================================

    (

        configuration,

        validation_nll,

        validation_scores

    ) = select_configuration(

        encoded,

        train_end,

        validation_end

    )

    print(

        f"VALIDACIJA | NLL {validation_nll:.8f}",

        flush=True

    )

    # =============================================================
    # 2. NEZAVISNI HRONOLOSKI TEST
    # =============================================================
    #
    # Konfiguracija je izabrana pre testa.
    #
    # Svaki test rezultat ulazi u memoriju tek nakon
    # formiranja njegove predikcije.
    #
    # Poslednje stanje memorije sadrzi sve istorijske
    # prelaze i neposredno se koristi za NEXT.
    #
    # =============================================================

    sequence = run_quantum_sequence(

        encoded,

        configuration,

        start_scoring=validation_end,

        stop_transition=transition_count,

        include_reference=True

    )

    test_targets = encoded[

        validation_end + 1:

    ]

    test_nll = conditional_nll(

        sequence.corrected,

        test_targets

    )

    uncorrected_nll = conditional_nll(

        sequence.uncorrected,

        test_targets

    )

    print(

        f"TEST       | NLL {test_nll:.8f}",

        flush=True

    )

    # =============================================================
    # 3. ZAVRSNA KVANTNA MEMORIJA
    # =============================================================

    final_model = sequence.model

    require(

        final_model.updates == transition_count,

        "Zavrsna memorija nije obradila celu istoriju."

    )

    final_model.validate_memory()

    # =============================================================
    # 4. NEXT
    # =============================================================

    prediction = predict_next(

        final_model,

        encoded[-1]

    )

    print(

        "NEXT       | " +

        format_combination(

            prediction.combination

        ),

        flush=True

    )

    # =============================================================
    # DETALJNA DIJAGNOSTIKA
    # =============================================================

    if DETAILS:

        print()

        print(

            f"Istorijska kola: {len(draws)}"

        )

        print(

            f"Istorijski prelazi: {transition_count}"

        )

        print(

            f"Trening: {train_end}"

        )

        print(

            f"Validacija: {validation_end - train_end}"

        )

        print(

            f"Test: {transition_count - validation_end}"

        )

        print()

        print("KVANTNA KONFIGURACIJA")

        print(

            f"Coupling: "

            f"{configuration.coupling:.8f}"

        )

        print(

            f"Phase scale: "

            f"{configuration.phase_scale:.8f}"

        )

        print(

            f"Readout angle: "

            f"{configuration.readout_angle:.8f}"

        )

        print()

        print("KVANTNA MEMORIJA")

        print(

            f"Broj memorija: "

            f"{N_CONTEXTS * N_NUMBERS}"

        )

        print(

            f"Memorijski kubiti: "

            f"{MEMORY_QUBITS}"

        )

        print(

            f"Interakcioni kubiti: "

            f"{COLLISION_QUBITS}"

        )

        print(

            f"Korekcioni kubiti: "

            f"{RECOVERY_QUBITS}"

        )

        coherence = final_model.coherence()

        print(

            f"Srednja koherencija: "

            f"{coherence.mean():.12f}"

        )

        purity = np.einsum(

            "...ij,...ji->...",

            final_model.memory,

            final_model.memory

        ).real

        print(

            f"Srednja cistoca memorije: "

            f"{purity.mean():.12f}"

        )

        print()

        print("TEST KVANTNE KOREKCIJE")

        print(

            f"Bez korekcije | NLL "

            f"{uncorrected_nll:.10f}"

        )

        print(

            f"Sa korekcijom | NLL "

            f"{test_nll:.10f}"

        )

        print(

            f"Razlika NLL: "

            f"{uncorrected_nll - test_nll:+.10f}"

        )

        print()

        print("NEXT SINDROMSKE MASE")

        mean_syndromes = (

            prediction.syndrome_masses.mean(

                axis=0

            )

        )

        for syndrome, mass in enumerate(

            mean_syndromes

        ):

            print(

                f"S={syndrome:02b} | "

                f"P={mass:.12f}"

            )

        print()

        print("NEXT NORMALIZACIJA")

        print(

            f"Log Z7: "

            f"{prediction.log_partition_value:.12f}"

        )

        print(

            f"NEXT P: "

            f"{prediction.probability:.14e}"

        )

        print(

            f"NEXT log P: "

            f"{prediction.log_probability:.12f}"

        )

        print(

            f"MAP podproblemi: "

            f"{prediction.expanded_nodes}"

        )

        print()

        print("NEXT KVANTNE VEROVATNOCE")

        for number in range(

            N_NUMBERS

        ):

            probability = (

                prediction.probabilities[

                    number

                ]

            )

            marginal = (

                prediction.marginals[

                    number

                ]

            )

            print(

                f"{number + 1:02d} | "

                f"Born={probability:.10f} | "

                f"Conditional={marginal:.10f}"

            )

        print()

        print("VALIDACIJA KVANTNIH KANALA")

        for candidate, score in validation_scores:

            print(

                f"G={candidate.coupling:.5f} | "

                f"Phase={candidate.phase_scale:.5f} | "

                f"NLL={score:.10f}"

            )

    data_signature = make_signature(

        encoded

    )

    memory_signature = make_signature(

        final_model.memory,

        prediction.probabilities,

        prediction.syndrome_masses

    )

    return DatasetResult(

        path=path,

        validation_nll=validation_nll,

        test_nll=test_nll,

        uncorrected_nll=uncorrected_nll,

        configuration=configuration,

        prediction=prediction,

        data_signature=data_signature,

        memory_signature=memory_signature

    )


# =====================================================================
# PROVERA ISTIH NEXT REZULTATA
# =====================================================================

def verify_duplicate_predictions(results):

    for first, second in itertools.combinations(

        results,

        2

    ):

        a = first.prediction

        b = second.prediction

        if a.combination != b.combination:

            continue

        print()

        print("PROVERA ISTOG NEXT REZULTATA")

        print(first.path.name)

        print(second.path.name)

        if first.data_signature == second.data_signature:

            print(

                "Upozorenje: identicni ulazni podaci."

            )

            continue

        if first.memory_signature == second.memory_signature:

            print(

                "Upozorenje: razliciti ulazi daju identicnu memoriju."

            )

            continue

        first_log = quantum_log_odds(

            a.probabilities

        )

        second_log = quantum_log_odds(

            b.probabilities

        )

        first_centered = (

            first_log -

            first_log.mean()

        )

        second_centered = (

            second_log -

            second_log.mean()

        )

        first_recheck = exact_global_map(

            first_log,

            DRAW_SIZE,

            MAX_CONSECUTIVE

        )

        second_recheck = exact_global_map(

            second_log,

            DRAW_SIZE,

            MAX_CONSECUTIVE

        )

        require(

            first_recheck.combination ==

            a.combination,

            "Prvi MAP nije ponovljiv."

        )

        require(

            second_recheck.combination ==

            b.combination,

            "Drugi MAP nije ponovljiv."

        )

        if (

            np.ptp(first_centered) < 1.0e-12

            or

            np.ptp(second_centered) < 1.0e-12

        ):

            print(

                "Upozorenje: degenerisana kvantna raspodela."

            )

            continue

        if np.allclose(

            first_centered,

            second_centered,

            atol=1.0e-12,

            rtol=1.0e-10

        ):

            print(

                "Upozorenje: prakticno iste uslovne raspodele."

            )

        else:

            print(

                "Razlicite kvantne memorije daju isti MAP maksimum."

            )


# =====================================================================
# MAIN
# =====================================================================

def main():

    print(LINE)

    print("Quantum Repetition Codes V2")

    print("Quantum Recurrent Memory | 78 Quantum Memories")

    print("Collision Learning | Five-Qubit Syndrome Recovery")

    print("Born Distribution | Exact Global MAP")

    print(

        LINE,

        flush=True

    )

    files = resolve_files()

    if RUN_INTERNAL_CHECKS:

        run_internal_checks()

    results = []

    for path in files:

        result = process_dataset(

            path

        )

        results.append(

            result

        )

    verify_duplicate_predictions(

        results

    )

    print()

    print(LINE)


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Repetition Codes V2
Quantum Recurrent Memory | 78 Quantum Memories
Collision Learning | Five-Qubit Syndrome Recovery
Born Distribution | Exact Global MAP
==================================================================

loto7_4740_k101.csv
VALIDACIJA | NLL 16.58843933
TEST       | NLL 16.58483621
NEXT       | 01 07 08 10 18 31 34

loto7_4740_k101_loto_2992.csv
VALIDACIJA | NLL 16.61161559
TEST       | NLL 16.60789248
NEXT       | 10 12 16 17 24 29 31

loto7_4740_k101_loto_plus_1748.csv
VALIDACIJA | NLL 16.63896246
TEST       | NLL 16.59848665
NEXT       | 01 10 15 18 27 31 34

==================================================================
"""



"""
- Kvantno kodiranje istorijskih kola.
- Kvantnu memoriju.
- Koherentnu interferenciju istorijskih stanja.
- Kvantno izdvajanje sindroma.
- Kontrolisanu kvantnu korekciju.
- Predikciju iz Bornovih verovatnoća.

Klasični deo ostaje za učitavanje CSV-a, upravljanje simulatorom, validaciju i dekodiranje rezultata.

V2 uklanja klasične ML prediktore iz V1.

Komponenta	                    V2
Klasični vremenski prediktori	Uklonjeni
Adam optimizator	            Uklonjen
Klasični regresor	            Nema
Kvantna memorija	            Qiskit
Učenje istorijskih prelaza	    Kvantni kanal
Interferencija	                Kvantne amplitude
Korekcija sindroma	            Qiskit, 5 kubita
Prediktivne verovatnoće	        Bornovo pravilo
Normalizacija i MAP	            Klasični egzaktni proračun

Svaki broj dobija dve trokubitske kvantne memorije. 
Istorijski prelazi menjaju njihova stanja preko interakcije sa pomoćnim kubitom. 
Model koristi ukupno 78 odvojenih memorija, što omogućava lokalnu simulaciju na M1 sa 16 GB RAM-a.

Klasična hronološka validacija bira intenzitet kvantne interakcije. 
Nema klasičnog ML modela koji izračunava predikcije.


Ključna razlika u odnosu na V1: istorijski rezultati menjaju kvantne matrice gustine pomoću Qiskit operatora. 
Predikcija nastaje merenjem tih memorija nakon korekcije. 
Nema klasičnih ML prediktora.

Matematički sam pregledao konstrukciju kanala, Krausove operatore, sindromsku korekciju, normalizaciju i MAP. 
Ugrađene su provere direktnog poređenja sa Qiskit simulacijom. 
"""
