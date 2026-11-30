"""
Requirement tests of the motivational alignment (specification section 3.4), with real nodes spinning in a
graph: the implemented part of PUR-2.

A language-model-based dialogue turns the purpose that a user states into missions with automatically
generated drive functions. The nodes involved are ``alignment.DriveAlignment`` (the drive that motivates
the alignment), ``alignment.PolicyAlignment`` (the dialogue, run by its execute service),
``robot_purpose.AlignmentMission`` and ``drive.DriveLLM`` (the missions and drives it creates). Guided
exploration, the other way of PUR-2, is not implemented and is not tested.

What is out of the scope of the tests is replaced by doubles:

- The language models: ``alignment`` talks to them through the ``ollama.Client`` and ``openai.OpenAI``
  clients. ``ScriptedLLM`` replaces both and answers each model (alignment, missions, drives) with the
  next reply of its script, so the tests need no network. The ``ollama`` and ``openai`` packages are not
  even needed: if they are not installed, empty stand-ins are registered before importing ``alignment``.
- The user and the chat window: the dialogue runs in a Tkinter window. The Tkinter classes used by
  ``alignment`` are replaced by headless widgets, and the window's main loop types the messages of a
  scripted user and presses the send button, so the real ``ChatInterface`` logic runs.
- The Commander, which creates the nodes: ``CommanderDouble`` answers ``commander/create`` and records the
  requests; the tests then build the requested nodes as an execution node does
  (``cls(name, class_name=class_name, **parameters)``) and add them to the graph.
"""

import importlib
import itertools
import os
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from std_msgs.msg import Float32

from cognitive_node_interfaces.msg import Activation, Evaluation, PerceptionStamped
from cognitive_node_interfaces.srv import Execute, IsSatisfied
from core.utils import class_from_classname, perception_dict_to_msg
from core_interfaces.srv import CreateNode

from cognitive_nodes.drive import DriveLLM
from cognitive_nodes.perception import DiscreteEventSimulatorPerception
from cognitive_nodes.robot_purpose import RobotPurpose


def _stand_in(module_name, **attributes):
    """Register an empty module if the real one is not installed (the clients are replaced in the tests)."""
    try:
        importlib.import_module(module_name)
    except ImportError:
        sys.modules[module_name] = types.SimpleNamespace(__name__=module_name, **attributes)


_stand_in("ollama", Client=None, chat=None)
_stand_in("openai", OpenAI=None)
alignment = importlib.import_module("cognitive_nodes.alignment")

_names = itertools.count()
ALIGNMENT_NEED = "alignment_need"  # PolicyAlignment deactivates the purpose with this name
NEED_NEIGHBOR = [{"name": ALIGNMENT_NEED, "node_type": "RobotPurpose"}]
PURPOSE = "Put the red cylinder in the blue basket."
FINAL_DESCRIPTION = "Final description: the robot must grasp the red cylinder and leave it in the basket."
MISSIONS = "<Answer>\n[[cylinder_in_hand, 0.5], [cylinder_in_basket, 0.7]]\n</Answer>"
HAND_DRIVE = "object1.x_position * object1.x_position"
BASKET_DRIVE = "(object1.x_position - object2.x_position)**2 + (object1.y_position - object2.y_position)**2"
DRIVES_BODY = (f"Mission1: [cylinder_in_hand, 0.5]\nDrive: {HAND_DRIVE}\n\n"
               f"Mission2: [cylinder_in_basket, 0.7]\nDrive: {BASKET_DRIVE}\n\n")
PROPOSAL = f"<Proposal>\n\n{DRIVES_BODY}Are these drive functions valid?\n\n</Proposal>"
FINAL_ANSWER = f"<Final answer>\n\n{DRIVES_BODY}</Final answer>"


# ---------------------------------------------------------------------------------------------------------
# Doubles
# ---------------------------------------------------------------------------------------------------------


def unique(base):
    return f"{base}_{next(_names)}"


class ScriptedLLM:
    """
    Double of the language models. Each model is identified by the initial prompt of its configuration
    (the first message of every request) and answers with the next reply of its script.
    """

    def __init__(self, prompts, scripts):
        self.roles = {prompts[role]["initial_prompt"]["content"]: role for role in scripts}
        self.scripts = {role: list(replies) for role, replies in scripts.items()}
        self.requests = []  # (role, model, messages)

    def reply(self, model, messages):
        role = self.roles[messages[0]["content"]]
        self.requests.append((role, model, messages))
        return self.scripts[role].pop(0)

    def ollama_client(self, host):
        def chat(model, messages, options=None):
            return SimpleNamespace(message=SimpleNamespace(content=self.reply(model, messages)))
        return SimpleNamespace(host=host, chat=chat)

    def openai_client(self, base_url=None, api_key=None):
        def create(model, messages):
            content = self.reply(model, messages)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])
        completions = SimpleNamespace(create=create)
        return SimpleNamespace(base_url=base_url, chat=SimpleNamespace(completions=completions))


class FakeText:
    """Headless text widget (input field or conversation display)."""

    def __init__(self, root, **options):
        self.text = ""
        root.widgets.append(self)

    def get(self, start, end):
        return self.text

    def delete(self, start, end):
        self.text = ""

    def insert(self, index, text):
        self.text += text

    def grid(self, **options):
        pass

    def bind(self, sequence, callback):
        pass

    def configure(self, **options):
        pass

    def yview(self, *args):
        pass


class FakeScrolledText(FakeText):
    pass


class FakeButton:
    """Headless button: keeps the command that pressing it runs."""

    def __init__(self, root, command=None, **options):
        self.command = command
        root.widgets.append(self)

    def grid(self, **options):
        pass

    def configure(self, command=None, **options):
        if command is not None:
            self.command = command


class FakeWindow:
    """Headless main window. Its main loop is the scripted user: it types each message and presses send."""

    def __init__(self, user_messages):
        self.user_messages = list(user_messages)
        self.widgets = []
        self.destroyed = False

    def title(self, text):
        pass

    def after(self, milliseconds, callback):
        callback()

    def destroy(self):
        self.destroyed = True

    def mainloop(self):
        user_input = next(w for w in self.widgets if type(w) is FakeText)
        send_button = next(w for w in self.widgets if isinstance(w, FakeButton))
        while self.user_messages and not self.destroyed:
            user_input.text = self.user_messages.pop(0)
            send_button.command()


class CommanderDouble(Node):
    """Double of the Commander: records the node creation requests and answers ``created``."""

    def __init__(self, created=True):
        super().__init__(unique("commander_double"))
        self.created = created
        self.requests = []
        self.service = self.create_service(CreateNode, "commander/create", self.create)

    def create(self, request, response):
        self.requests.append((request.name, request.class_name, yaml.safe_load(request.parameters)))
        response.created = self.created
        return response

    def build_requested_nodes(self, graph):
        """Build the requested nodes as an execution node does, and add them to the graph."""
        return {name: graph.add(class_from_classname(class_name)(name, class_name=class_name, **parameters))
                for name, class_name, parameters in self.requests}


class SensorDouble(Node):
    """Double of a sensor: publishes ``value`` as a Float32 every ``period`` s."""

    def __init__(self, topic, value, period=0.02):
        super().__init__(unique("sensor_double"))
        self.value = value
        self.publisher = self.create_publisher(Float32, topic, 10)
        self.timer = self.create_timer(period, self.tick)

    def tick(self):
        self.publisher.publish(Float32(data=float(self.value)))


@pytest.fixture
def prompts():
    """The prompts of the alignment, as PolicyAlignment reads them (prompts.yaml of the package)."""
    path = os.path.join(get_package_share_directory("cognitive_nodes"), "config", "prompts.yaml")
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


@pytest.fixture
def dialogue(monkeypatch, tmp_path, prompts):
    """
    Script the dialogue: the user states the purpose and accepts the proposed drives; the models answer with
    the final description, the missions and the drive functions. Returns the language model double.
    """
    monkeypatch.chdir(tmp_path)  # the conversation is saved in the working directory
    llm = ScriptedLLM(prompts, {
        "alignment_prompt": [FINAL_DESCRIPTION],
        "missions_prompt": [MISSIONS],
        "drives_prompt": [PROPOSAL, FINAL_ANSWER],
    })
    monkeypatch.setattr(alignment, "Client", llm.ollama_client)
    monkeypatch.setattr(alignment, "OpenAI", llm.openai_client)
    user = [PURPOSE, "Yes, they are valid."]
    monkeypatch.setattr(alignment, "tk", SimpleNamespace(Tk=lambda: FakeWindow(user), Text=FakeText,
                                                         Button=FakeButton, END="end", WORD="word"))
    monkeypatch.setattr(alignment, "scrolledtext", SimpleNamespace(ScrolledText=FakeScrolledText))
    monkeypatch.setattr(alignment, "messagebox", MagicMock(name="messagebox"))
    return llm


def wait_for_activation(graph, name, condition, timeout=10.0):
    received = graph.subscribe(Activation, f"cognitive_node/{name}/activation")
    graph.wait_for(lambda: any(condition(msg) for msg in received), timeout,
                   message=f"an activation of {name} that meets the condition")
    return next(msg for msg in received if condition(msg))


def build_alignment(graph, created=True):
    """The alignment need, its drive, the alignment policy and the Commander double."""
    need = graph.add(RobotPurpose(name=ALIGNMENT_NEED, weight=1.0, purpose_type="Need"))
    drive = graph.add(alignment.DriveAlignment(name=unique("alignment_drive"), neighbors=NEED_NEIGHBOR))
    policy = graph.add(alignment.PolicyAlignment(name=unique("alignment_policy"),
                                                 prompts_file="prompts.yaml"))
    commander = graph.add(CommanderDouble(created=created))
    return need, drive, policy, commander


def user_text(messages):
    """Text of the user messages of a request to a model."""
    return "\n".join(m["content"] for m in messages if isinstance(m, dict) and m.get("role") == "user")


def perception_stamped(sensor, **values):
    msg = PerceptionStamped()
    msg.perception = perception_dict_to_msg({sensor: [values]})
    return msg


def publish_objects(graph, cylinder, basket):
    """Publish the positions of the cylinder (object1) and the basket (object2) in the type DriveLLM reads."""
    for sensor, (x, y) in (("object1", cylinder), ("object2", basket)):
        publisher = graph.publisher(PerceptionStamped, f"/perception/{sensor}/value")
        graph.wait_for(lambda: publisher.get_subscription_count() > 0,
                       message=f"the subscription to {sensor}")
        publisher.publish(perception_stamped(sensor, x_position=float(x), y_position=float(y)))


def wait_for_evaluation(graph, drive, condition, timeout=10.0):
    received = graph.subscribe(Evaluation, f"drive/{drive}/evaluation")
    graph.wait_for(lambda: any(condition(msg) for msg in received), timeout,
                   message=f"an evaluation of {drive} that meets the condition")
    return next(msg for msg in received if condition(msg))


# ---------------------------------------------------------------------------------------------------------
# PUR-2 (implemented part): users can transmit purposes to the robot by motivational alignment, in which a
# language-model-based dialogue turns a stated purpose into missions with automatically generated drive
# functions.
# ---------------------------------------------------------------------------------------------------------


@pytest.mark.req("PUR-2")
def test_alignment_drive_motivates_the_alignment_while_the_need_is_active(ros_graph):
    drive = unique("alignment_drive")
    ros_graph.add(RobotPurpose(name=ALIGNMENT_NEED, weight=1.0, purpose_type="Need"))
    ros_graph.add(alignment.DriveAlignment(name=drive, neighbors=NEED_NEIGHBOR))

    evaluation = wait_for_evaluation(ros_graph, drive, lambda msg: True)
    activation = wait_for_activation(ros_graph, drive, lambda msg: msg.activation > 0.0)

    assert evaluation.evaluation == 1.0  # never satisfied by itself
    assert activation.activation == pytest.approx(1.0)


@pytest.mark.req("PUR-2")
def test_dialogue_turns_the_stated_purpose_into_missions_and_drive_functions(ros_graph, dialogue):
    _, _, policy, commander = build_alignment(ros_graph)

    response = ros_graph.call(Execute, f"policy/{policy.name}/execute", timeout=20.0)

    assert response.policy == policy.name
    assert [(name, class_name) for name, class_name, _ in commander.requests] == [
        ("cylinder_in_hand_mission", "cognitive_nodes.robot_purpose.AlignmentMission"),
        ("cylinder_in_hand_drive", "cognitive_nodes.drive.DriveLLM"),
        ("cylinder_in_basket_mission", "cognitive_nodes.robot_purpose.AlignmentMission"),
        ("cylinder_in_basket_drive", "cognitive_nodes.drive.DriveLLM"),
    ]
    parameters = {name: params for name, _, params in commander.requests}
    assert parameters["cylinder_in_hand_mission"] == {
        "weight": 0.5, "drive_id": "cylinder_in_hand_drive", "purpose_type": "Mission", "terminal": False}
    assert parameters["cylinder_in_basket_mission"] == {
        "weight": 0.7, "drive_id": "cylinder_in_basket_drive", "purpose_type": "Mission", "terminal": True}
    assert parameters["cylinder_in_basket_drive"] == {
        "drive_function": BASKET_DRIVE,
        "neighbors": [{"name": "cylinder_in_basket_mission", "node_type": "RobotPurpose"}]}
    assert parameters["cylinder_in_hand_drive"]["drive_function"] == HAND_DRIVE


@pytest.mark.req("PUR-2")
def test_the_stated_purpose_reaches_the_models_that_generate_missions_and_drives(ros_graph, dialogue):
    _, _, policy, _ = build_alignment(ros_graph)

    ros_graph.call(Execute, f"policy/{policy.name}/execute", timeout=20.0)

    roles = [role for role, _, _ in dialogue.requests]
    assert roles == ["alignment_prompt", "missions_prompt", "drives_prompt", "drives_prompt"]
    texts = [user_text(messages) for _, _, messages in dialogue.requests]
    assert PURPOSE in texts[0]
    assert FINAL_DESCRIPTION in texts[1]
    assert FINAL_DESCRIPTION in texts[2] and MISSIONS in texts[2]
    assert "Yes, they are valid." in texts[3]  # the feedback of the user on the proposed drives


@pytest.mark.req("PUR-2")
def test_alignment_need_is_satisfied_once_the_missions_are_created(ros_graph, dialogue):
    _, drive, policy, _ = build_alignment(ros_graph)
    wait_for_activation(ros_graph, drive.name, lambda msg: msg.activation > 0.0)

    ros_graph.call(Execute, f"policy/{policy.name}/execute", timeout=20.0)

    wait_for_activation(ros_graph, ALIGNMENT_NEED, lambda msg: msg.activation == 0.0)
    wait_for_activation(ros_graph, drive.name, lambda msg: msg.activation == 0.0)


@pytest.mark.req("PUR-2")
def test_created_missions_are_purposes_whose_drives_evaluate_the_generated_functions(ros_graph, dialogue):
    _, _, policy, commander = build_alignment(ros_graph)
    ros_graph.call(Execute, f"policy/{policy.name}/execute", timeout=20.0)
    commander.build_requested_nodes(ros_graph)
    mission, drive = "cylinder_in_basket_mission", "cylinder_in_basket_drive"

    publish_objects(ros_graph, cylinder=(0.2, 0.1), basket=(0.8, 0.9))
    far = wait_for_evaluation(ros_graph, drive, lambda msg: msg.evaluation > 0.0)
    weight = wait_for_activation(ros_graph, mission, lambda msg: True)
    satisfaction_far = ros_graph.call(IsSatisfied, f"robot_purpose/{mission}/get_satisfaction")

    assert far.evaluation == pytest.approx(0.6 ** 2 + 0.8 ** 2)  # value of the generated drive function
    assert weight.activation == pytest.approx(0.7)
    assert (satisfaction_far.purpose_type, satisfaction_far.terminal) == ("Mission", True)
    assert not satisfaction_far.satisfied

    publish_objects(ros_graph, cylinder=(0.8, 0.9), basket=(0.8, 0.9))  # the cylinder is in the basket
    wait_for_evaluation(ros_graph, drive, lambda msg: msg.evaluation < 0.01)

    assert ros_graph.call(IsSatisfied, f"robot_purpose/{mission}/get_satisfaction").satisfied


@pytest.mark.req("PUR-2")
@pytest.mark.xfail(
    strict=True,
    reason="Known defect: tareas_pendientes.md §1 #3: DriveLLM subscribes to perception/*/value with "
           "PerceptionStamped, but perceptions publish Container (in the same process, building the drive "
           "raises RCLError 'invalid allocator'; in another process, the topics do not match)",
)
def test_drive_of_a_mission_evaluates_the_readings_of_the_perception_nodes(ros_graph):
    drive, cylinder, basket = unique("mission_drive"), unique("cylinder"), unique("basket")
    for sensor in (cylinder, basket):
        ros_graph.add(DiscreteEventSimulatorPerception(name=sensor, default_msg="std_msgs.msg.Float32",
                                                       default_topic=f"test_alignment/{sensor}"))
        ros_graph.add(SensorDouble(f"test_alignment/{sensor}", 0.3))
    ros_graph.add(DriveLLM(name=drive, drive_function=f"{cylinder}.data - {basket}.data"))

    evaluation = wait_for_evaluation(ros_graph, drive, lambda msg: True, timeout=3.0)
    assert evaluation.evaluation == pytest.approx(0.0)


@pytest.mark.req("PUR-2")
@pytest.mark.xfail(
    strict=True,
    reason="Known defect: tareas_pendientes.md §1 #37: DriveLLM takes the functions used in the drive function "
           "(abs, min...) as sensors, subscribes to /perception/abs/value and waits for it forever",
)
def test_drive_function_can_use_functions(ros_graph):
    drive = unique("abs_drive")
    ros_graph.add(DriveLLM(name=drive, drive_function="abs(object1.x_position - object2.x_position)"))

    publish_objects(ros_graph, cylinder=(0.2, 0.1), basket=(0.8, 0.9))

    evaluation = wait_for_evaluation(ros_graph, drive, lambda msg: True, timeout=3.0)
    assert evaluation.evaluation == pytest.approx(0.6)


@pytest.mark.req("PUR-2")
@pytest.mark.xfail(
    strict=True,
    reason="Known defect: tareas_pendientes.md §1 #38: DriveLLM.evaluate replaces every '.' of the drive function by "
           "'_', also the decimal points of its constants (1.5 becomes 1_5, that is, 15)",
)
def test_drive_function_can_use_decimal_constants(ros_graph):
    drive = unique("decimal_drive")
    ros_graph.add(DriveLLM(name=drive, drive_function="1.5 * object1.x_position + 0 * object2.x_position"))

    publish_objects(ros_graph, cylinder=(0.4, 0.1), basket=(0.8, 0.9))

    assert wait_for_evaluation(ros_graph, drive, lambda msg: True).evaluation == pytest.approx(0.6)


@pytest.mark.req("PUR-2")
@pytest.mark.xfail(
    strict=True,
    reason="Known defect: tareas_pendientes.md §1 #39: ChatInterface.generate_missions passes [objects, needs_list], "
           "two lists, as context messages: the request to the missions model has lists instead of messages",
)
def test_every_request_to_the_models_is_a_list_of_role_and_content_messages(ros_graph, dialogue):
    _, _, policy, _ = build_alignment(ros_graph)

    ros_graph.call(Execute, f"policy/{policy.name}/execute", timeout=20.0)

    for role, _, messages in dialogue.requests:
        for message in messages:
            assert isinstance(message, dict) and set(message) == {"role", "content"}, (role, message)


@pytest.mark.req("PUR-2")
@pytest.mark.xfail(
    strict=True,
    reason="Known defect: tareas_pendientes.md §1 #40: PolicyAlignment.create_missions_drives checks the truth value "
           "of the CreateNode responses, not their 'created' field, so a failed creation counts as a success",
)
def test_alignment_need_stays_active_if_the_missions_cannot_be_created(ros_graph, dialogue):
    _, _, policy, commander = build_alignment(ros_graph, created=False)

    ros_graph.call(Execute, f"policy/{policy.name}/execute", timeout=20.0)

    assert len(commander.requests) == 4  # every creation was requested, and refused
    assert wait_for_activation(ros_graph, ALIGNMENT_NEED, lambda msg: True).activation == 1.0


@pytest.mark.req("PUR-2")
@pytest.mark.xfail(
    strict=True, raises=ImportError,
    reason="Known defect: tareas_pendientes.md §1 #1: llm_exploration.py cannot be imported, so the LLM "
           "experiments (fruit_shop_llm, fruit_serve_llm, pump_panel_llm) do not start",
)
def test_llm_exploration_module_can_be_imported():
    importlib.import_module("cognitive_nodes.llm_exploration")
