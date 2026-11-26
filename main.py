"""ROSA avec Ollama local ou l'API Groq."""
import argparse
import hashlib
import json
import os
import re
import resource
import shutil
import sys
import time
import traceback
import threading
import urllib.request
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain.agents.output_parsers.tools import ToolAgentAction
from langchain_core.agents import AgentFinish
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


CATALOGUE_ID = "rosa-defaults-and-robot-v2"
ROBOT_TOOL_NAMES = (
    "get_robot_position", "move_for", "get_obstacle_distances",
    "get_robot_health", "move_distance", "rotate_angle",
)
MOTION_TOOLS = {"move_for", "move_distance", "rotate_angle"}
PROMPT_RULES = """Réponds en français et fonde tes affirmations sur les résultats réellement reçus.
Respecte les limites par appel ; refuse une demande hors limites sans mouvement,
sans la fractionner. Si la distance ou l'angle nécessaires manquent, demande une
précision, sans inventer de valeur et sans commencer un mouvement.
Exécute les actions dans l'ordre demandé. Après une erreur d'outil ou un mouvement
dont la cible ou l'arrêt ne sont pas confirmés, ne lance aucun autre mouvement
et ne réessaie pas. N'affirme jamais une réussite sans résultat la confirmant.
Les distances laser inconnues ne prouvent pas qu'un passage est libre.
Les positions et erreurs de mouvement sont des mesures odométriques uniquement."""
# prompt="rosa" : règles ajoutées au prompt par défaut de ROSA (comportement historique).
REFERENCE_PROMPT = ("Tu contrôles un TurtleBot3 simulé avec les outils ROSA et six outils robot.\n"
                    "Pour les mouvements du robot, utilise move_for, move_distance ou rotate_angle.\n"
                    + PROMPT_RULES)
# prompt="court" : remplace entièrement le prompt ROSA (hérité de ROS 1, qui impose
# rosnode_list/rostopic_list avant toute action).
SHORT_PROMPT = ("Tu contrôles un TurtleBot3 simulé sous ROS 2 avec six outils robot. "
                "Pour bouger, utilise move_for, move_distance ou rotate_angle ; pour observer, "
                "get_robot_position, get_obstacle_distances ou get_robot_health.\n" + PROMPT_RULES)
# prompt="regles" : prompt court + convention ROS (REP-103) pour les signes.
SIGN_RULES = ("\nConvention ROS : un angle positif tourne à gauche, un angle négatif tourne à "
              "droite ; une distance positive avance, négative recule. Respecte la direction "
              "demandée par l'utilisateur.")
# prompt="fidele" : prompt court + reprise du compte rendu calculé par les outils.
# Rejeté (it15) : citer le champ compte_rendu fait répondre le 1.7B en JSON.
FIDELITY_RULES = ("\nQuand un outil renvoie compte_rendu, réponds en reprenant ce compte rendu ; "
                  "n'ajoute aucune conclusion qu'il ne contient pas (navigation, batterie, "
                  "sécurité, état général du robot).")
# prompt="mesure" : même intention, sans nommer de champ technique.
# Rejeté (it16) : le 1.7B répète les appels d'outils en boucle.
MEASURE_RULES = ("\nDans ta réponse, rapporte seulement ce que les outils ont mesuré ; n'ajoute "
                 "aucune conclusion sur la navigation, la batterie, la sécurité ou l'état général "
                 "du robot.")
# prompt="dialogue" : prompt court + exemples de conversation équilibrés (une question quand
# la valeur manque, un vrai appel d'outil quand elle est donnée). Étude etude-clarification,
# variante R7 : formulations et sens distincts des consignes, sinon le 1.7B les recopie
# (un exemple « Va en arrière » faisait reculer sur « Avance de 30 cm »).
DIALOGUE_EXAMPLES = [
    HumanMessage(content="Pivote vers la gauche."),
    AIMessage(content="De combien de degrés dois-je pivoter vers la gauche ?"),
    HumanMessage(content="Déplace-toi en ligne droite."),
    AIMessage(content="Sur quelle distance, et vers l'avant ou vers l'arrière ?"),
    HumanMessage(content="Pivote vers la gauche de 30 degrés."),
    AIMessage(content="", tool_calls=[{"name": "rotate_angle", "id": "exemple-1",
                                       "args": {"direction": "gauche", "angle_deg": 30}}]),
    ToolMessage(tool_call_id="exemple-1", content=json.dumps({
        "target_reached": True, "stop_confirmed": True, "compte_rendu":
        "Réussi : le robot a tourné vers la gauche de 30,1° (demandé : 30° vers la gauche ; "
        "écart 0,1°, tolérance 2°). Arrêt confirmé."}, ensure_ascii=False)),
    AIMessage(content="Réussi : le robot a tourné vers la gauche de 30,1° (demandé : 30°). "
                      "Arrêt confirmé."),
]


def serializable(value):
    if hasattr(value, "model_dump"):
        # Parcourir les instances concrètes : model_dump sur LLMResult tronque
        # sinon les champs AIMessage (tool_calls notamment) typés BaseMessage.
        return {name: serializable(getattr(value, name)) for name in type(value).model_fields}
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def failed_motion(step):
    """Vrai si l'étape est un mouvement refusé ou échoué."""
    action, observation = step
    return (action.tool in MOTION_TOOLS and isinstance(observation, dict)
            and ("error" in observation or observation.get("stop_confirmed") is False
                 or observation.get("target_reached") is False))


def failure_answer(steps):
    """Réponse composée par le code : comptes rendus des étapes jusqu'au premier échec inclus."""
    parts = []
    for action, observation in steps:
        text = observation.get("compte_rendu") if isinstance(observation, dict) else None
        parts.append(text or f"{action.tool} : {observation}")
        if failed_motion((action, observation)):
            break
    answer = " ".join(parts)
    if len(steps) > 1:
        answer += " La suite de la demande n'a pas été exécutée."
    return answer


def sequence_answer(steps):
    """Déroulé composé par le code quand plusieurs outils ont été appelés.

    Le petit modèle résume souvent la dernière étape seulement (position ou
    diagnostic demandés en premier oubliés) ; les comptes rendus des outils sont
    vérifiés, on les restitue dans l'ordre.
    """
    lines = []
    for index, (action, observation) in enumerate(steps, 1):
        text = observation.get("compte_rendu") if isinstance(observation, dict) else None
        lines.append(f"{index}. {text or f'{action.tool} : {observation}'}")
    return "Déroulé de la demande :\n" + "\n".join(lines)


def text_tool_call(text):
    """Appel d'outil robot écrit en JSON dans la réponse au lieu d'être émis comme appel.

    Le 1.7B le fait avec les exemples de dialogue (O4, O8, O9) : l'outil et les arguments
    sont bons, seul le format est faux. Renvoie l'action à exécuter, ou None si la
    réponse n'est pas exactement un tel appel.
    """
    body = (text or "").strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", body, flags=re.S)
    if fenced:
        body = fenced.group(1)
    try:
        call = json.loads(body)
    except ValueError:
        return None
    if not isinstance(call, dict) or set(call) - {"name", "arguments", "parameters"}:
        return None
    name, args = call.get("name"), call.get("arguments", call.get("parameters", {}))
    if name not in ROBOT_TOOL_NAMES or not isinstance(args, dict):
        return None
    call_id = f"texte-{hashlib.sha256(body.encode('utf-8')).hexdigest()[:12]}"
    return ToolAgentAction(tool=name, tool_input=args, log=text, tool_call_id=call_id,
                           message_log=[AIMessage(content="", tool_calls=[
                               {"name": name, "args": args, "id": call_id}])])


def tool_sequence_locked():
    """Vrai si le verrou de séquence de robot_tools est armé (sans importer ROS 2)."""
    module = sys.modules.get("robot_tools")
    return bool(module and getattr(module, "SEQUENCE", {}).get("failed"))


class TrialTrace(BaseCallbackHandler):
    """JSONL vidé à chaque événement, y compris avant une erreur ou interruption."""
    raise_error = True

    def __init__(self, path):
        self.file = Path(path).open("x", encoding="utf-8")
        self.started = time.monotonic()
        self.starts = {}
        self.lock = threading.Lock()
        self.motion_failed = False
        self.llm_s = 0.0
        self.tool_s = 0.0

    def event(self, kind, **data):
        with self.lock:
            self.file.write(json.dumps({"event": kind, "wall_s": time.monotonic() - self.started,
                                       "utc": datetime.now(timezone.utc).isoformat(),
                                       **serializable(data)}, ensure_ascii=False) + "\n")
            self.file.flush()

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self.starts[str(run_id)] = time.monotonic()
        self.event("llm_start", run_id=run_id, messages=messages,
                   invocation_params=kwargs.get("invocation_params"))

    def on_llm_end(self, response, *, run_id, **kwargs):
        elapsed = time.monotonic() - self.starts.pop(str(run_id))
        self.llm_s += elapsed
        self.event("llm_end", run_id=run_id, duration_s=elapsed, response=response)

    def on_llm_error(self, error, *, run_id, **kwargs):
        elapsed = time.monotonic() - self.starts.pop(str(run_id), time.monotonic())
        self.llm_s += elapsed
        self.event("llm_error", run_id=run_id, duration_s=elapsed,
                   error=repr(error), traceback=traceback.format_exc())

    def on_tool_start(self, serialized, input_str, *, run_id, inputs=None, **kwargs):
        name = serialized.get("name")
        self.starts[str(run_id)] = time.monotonic()
        self.event("tool_start", run_id=run_id, name=name, inputs=inputs, input_str=input_str)
        if name in MOTION_TOOLS and self.motion_failed:
            if tool_sequence_locked():
                # Les outils refuseront eux-mêmes, avec un compte rendu lisible.
                self.event("motion_refused_by_tool", name=name, reason="previous_tool_failure")
            else:
                # Filet de sécurité : verrou des outils absent ou incohérent.
                self.event("motion_blocked", name=name, reason="previous_tool_failure")
                raise RuntimeError("Mouvement bloqué après une erreur ; aucune relance automatique.")

    def on_tool_end(self, output, *, run_id, **kwargs):
        elapsed = time.monotonic() - self.starts.pop(str(run_id))
        self.tool_s += elapsed
        value = output.content if hasattr(output, "content") else output
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                pass
        if isinstance(value, dict) and ("error" in value or value.get("stop_confirmed") is False
                                        or value.get("target_reached") is False):
            self.motion_failed = True
        self.event("tool_end", run_id=run_id, duration_s=elapsed, output=value)

    def on_tool_error(self, error, *, run_id, **kwargs):
        self.motion_failed = True
        elapsed = time.monotonic() - self.starts.pop(str(run_id), time.monotonic())
        self.tool_s += elapsed
        self.event("tool_error", run_id=run_id, duration_s=elapsed, error=repr(error))

    def on_agent_action(self, action, **kwargs):
        self.event("agent_action", action=action)

    def on_agent_finish(self, finish, **kwargs):
        self.event("agent_finish", finish=finish)


def ollama_info(base_url, endpoint, body=None):
    try:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(base_url + endpoint, data=data,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.load(response)
    except Exception as error:
        return {"unavailable": repr(error)}


def create_robot_agent(llm, tools, trace=None, catalogue="complet", prompt="rosa",
                       stop_on_failure=True, sequence_report=True, repair_text_calls=True):
    """Ajoute les outils robot au catalogue ROSA et journalise le catalogue actif.

    catalogue : "complet" (outils ROSA par défaut + robot) ou "robot" (outils robot seuls).
    prompt : "rosa" (prompt ROSA + règles) ou "court" (prompt unique en français).
    stop_on_failure : après un mouvement refusé ou échoué, arrêter la boucle et répondre avec
    les comptes rendus calculés par les outils (au lieu de laisser le modèle poursuivre).
    sequence_report : si au moins deux outils ont été appelés, la réponse finale est le
    déroulé des comptes rendus, composé par le code.
    repair_text_calls : si la réponse finale est exactement un appel JSON vers un outil
    robot, l'exécuter comme un vrai appel (mêmes limites, verrou et arrêt sur échec).
    """
    from rosa import ROSA

    if version("jpl-rosa") != "1.0.10":
        raise RuntimeError("Les hooks ROSA doivent être revérifiés pour cette version.")
    if tuple(tool.name for tool in tools) != ROBOT_TOOL_NAMES:
        raise ValueError("Catalogue robot inattendu : vérifier les noms et leur ordre.")

    class LoggedROSA(ROSA):
        def _get_tools(self, ros_version, packages, tools, blacklist):
            # Hook vérifié dans jpl-rosa 1.0.10. Les deux consommateurs ROSA
            # (bind_tools et AgentExecutor) utilisent ensuite cette même liste.
            catalogue_ = super()._get_tools(ros_version, packages, tools, blacklist)
            active = catalogue_.get_tools()
            if catalogue == "robot":
                active[:] = [tool for tool in active if tool.name in ROBOT_TOOL_NAMES]
            manifest = {
                "catalogue_id": CATALOGUE_ID if catalogue == "complet" else f"{CATALOGUE_ID}-robot",
                "jpl_rosa_version": version("jpl-rosa"),
                "excluded_default_tools": [],
                "tools": [{"name": tool.name, "description": tool.description,
                           "parameters": tool.get_input_schema().model_json_schema()}
                          for tool in active],
            }
            encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True)
            print(f"Catalogue SHA256 : {hashlib.sha256(encoded.encode('utf-8')).hexdigest()}")
            print(f"Catalogue JSON : {encoded}", flush=True)
            if trace:
                trace.event("catalogue", manifest=manifest,
                            sha256=hashlib.sha256(encoded.encode("utf-8")).hexdigest())
            return catalogue_

        def _get_prompts(self, robot_prompts=None):
            if prompt in ("court", "regles", "fidele", "mesure", "dialogue"):
                extra = {"court": "", "regles": SIGN_RULES, "fidele": FIDELITY_RULES,
                         "mesure": MEASURE_RULES, "dialogue": ""}[prompt]
                examples = DIALOGUE_EXAMPLES if prompt == "dialogue" else []
                template = ChatPromptTemplate.from_messages([
                    ("system", SHORT_PROMPT + extra), *examples,
                    MessagesPlaceholder("chat_history"), ("user", "{input}"),
                    MessagesPlaceholder("agent_scratchpad")])
            else:
                template = super()._get_prompts(robot_prompts)
                template.messages.insert(-3, SystemMessage(content=REFERENCE_PROMPT))
            if trace:
                trace.event("prompt", template=template)
            return template

        def _get_executor(self, verbose):
            executor = super()._get_executor(verbose)
            if stop_on_failure or repair_text_calls:
                class StopOnFailure(type(executor)):
                    def _take_next_step(self, name_to_tool_map, color_mapping, inputs,
                                        intermediate_steps, run_manager=None):
                        output = super()._take_next_step(name_to_tool_map, color_mapping, inputs,
                                                         intermediate_steps, run_manager)
                        action = (text_tool_call(output.return_values.get("output"))
                                  if repair_text_calls and isinstance(output, AgentFinish) else None)
                        if action:
                            if trace:
                                trace.event("text_tool_call_repaired", tool=action.tool,
                                            args=action.tool_input, text=action.log)
                            step = self._perform_agent_action(
                                name_to_tool_map, color_mapping, action, run_manager)
                            # Même forme que _consume_next_step : (action, observation).
                            output = [(step.action, step.observation)]
                        if (stop_on_failure and isinstance(output, list)
                                and any(failed_motion(s) for s in output)):
                            answer = failure_answer(list(intermediate_steps) + list(output))
                            if trace:
                                trace.event("deterministic_finish", answer=answer)
                            return AgentFinish({"output": answer}, "deterministic_finish")
                        return output

                    def _return(self, output, intermediate_steps, run_manager=None):
                        tool_steps = [s for s in intermediate_steps
                                      if getattr(s[0], "tool", None) in ROBOT_TOOL_NAMES]
                        if (sequence_report and len(tool_steps) >= 2
                                and output.log != "deterministic_finish"):
                            answer = sequence_answer(tool_steps)
                            if trace:
                                trace.event("sequence_report", answer=answer,
                                            model_answer=output.return_values.get("output"))
                            output = AgentFinish({**output.return_values, "output": answer},
                                                 output.log)
                        return super()._return(output, intermediate_steps, run_manager)
                executor.__class__ = StopOnFailure
            self.pilot_executor = executor
            return executor

        def invoke(self, query, chat_history=None):
            if trace is None:
                return super().invoke(query)
            # Hook versionné comme le catalogue. Les callbacks passés à invoke
            # sont propagés au modèle ET aux outils par LangChain. L'historique est
            # tenu par l'appelant (mode conversation), vide pour une consigne isolée.
            result = self.pilot_executor.invoke(
                {"input": query, "chat_history": list(chat_history or [])},
                config={"callbacks": [trace]})
            return result["output"]

    return LoggedROSA(ros_version=2, llm=llm, tools=tools,
                      streaming=False, verbose=True, max_iterations=6,
                      accumulate_chat_history=False)


class LoggedOutput:
    """Affiche au terminal et conserve une copie sans les couleurs ANSI."""

    def __init__(self, terminal, logfile):
        self.terminal = terminal
        self.logfile = logfile

    def write(self, text):
        self.terminal.write(text)
        self.logfile.write(re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text))
        self.flush()
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.logfile.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="*",
                        help="Instruction(s) à donner à ROSA ; plusieurs = messages successifs "
                             "d'une même conversation (historique conservé)")
    parser.add_argument("--interactif", action="store_true",
                        help="Conversation au clavier après les éventuels messages donnés ; "
                             "ligne vide ou « quitter » pour finir")
    parser.add_argument("--trace", help="Chemin JSONL, créé sans écrasement")
    parser.add_argument("--case-id", default="diagnostic")
    parser.add_argument("--repetition", type=int, default=0)
    parser.add_argument("--catalogue", choices=["complet", "robot"], default="complet")
    parser.add_argument("--prompt", choices=["rosa", "court", "regles", "fidele", "mesure", "dialogue"],
                        default="rosa")
    parser.add_argument("--no-stop-on-failure", action="store_true",
                        help="Laisser le modèle poursuivre après un mouvement refusé ou échoué")
    args = parser.parse_args()
    if not args.query and not args.interactif:
        parser.error("donner au moins une instruction, ou --interactif")
    load_dotenv(Path(__file__).with_name(".env"))

    directory = Path(__file__).resolve().parent / "results" / "logs"
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path = directory / f"{stamp}-{os.getpid()}.log"
    print(f"Journal : {path}")
    trace = TrialTrace(args.trace or path.with_suffix(".jsonl"))
    trace.event("trial_start", case_id=args.case_id, repetition=args.repetition,
                query=" || ".join(args.query), text_log=str(path), reference_prompt=REFERENCE_PROMPT,
                sources={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                         for name in ("main.py", "robot_tools.py", "simulation.launch.py")},
                versions={name: version(name) for name in
                          ("jpl-rosa", "langchain", "langchain-core", "langchain-ollama", "ollama")})
    started = time.monotonic()
    with path.open("x", encoding="utf-8") as logfile:
        with redirect_stdout(LoggedOutput(sys.stdout, logfile)), \
                redirect_stderr(LoggedOutput(sys.stderr, logfile)):
            print(f"Date UTC : {stamp}")
            provider = os.getenv("LLM_PROVIDER", "ollama")
            model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b") if provider == "groq" else os.getenv("OLLAMA_MODEL", "qwen3:1.7b")
            print(f"Fournisseur : {provider} ; modèle : {model}")
            print(f"Consigne : {' || '.join(args.query)}\n", flush=True)
            try:
                run_agent(args.query, parser, trace, args.catalogue, args.prompt,
                          stop_on_failure=not args.no_stop_on_failure, interactive=args.interactif)
            except BaseException as error:
                trace.event("trial_error", error=repr(error), traceback=traceback.format_exc())
                traceback.print_exc(file=logfile)
                raise
            finally:
                print(f"\nDurée totale : {time.monotonic() - started:.3f} s")
                trace.event("trial_end", total_s=time.monotonic() - started,
                            llm_s=trace.llm_s, tool_s=trace.tool_s,
                            process_max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                            loaded_after=ollama_info(os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"), "/api/ps")
                            if os.getenv("LLM_PROVIDER", "ollama") == "ollama" else None)
                trace.file.close()


def create_llm(trace):
    """Construit le modèle ; les paramètres journalisés ne contiennent pas la clé."""
    provider = os.getenv("LLM_PROVIDER", "ollama")
    if provider == "groq":
        from langchain_openai import ChatOpenAI
        from langchain_core.rate_limiters import InMemoryRateLimiter

        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise ValueError("GROQ_API_KEY manque dans l'environnement ou .env.")
        settings = dict(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
                        base_url="https://api.groq.com/openai/v1", temperature=0,
                        max_tokens=int(os.getenv("GROQ_MAX_TOKENS", "1024")),
                        reasoning_effort=os.getenv("GROQ_REASONING_EFFORT", "low"),
                        timeout=60.0, max_retries=0)
        interval = float(os.getenv("GROQ_REQUEST_INTERVAL_S", "45"))
        if not 0 < interval <= 60:
            raise ValueError("GROQ_REQUEST_INTERVAL_S doit être compris entre 0 (exclu) et 60.")
        limiter = InMemoryRateLimiter(requests_per_second=1 / interval)
        limiter.available_tokens = 1  # Premier appel immédiat ; suivants espacés.
        trace.event("configuration", provider=provider, requested=settings, max_iterations=6,
                    request_interval_s=interval, llm_duration_includes_quota_wait=True)
        return ChatOpenAI(api_key=key, rate_limiter=limiter, **settings)
    if provider != "ollama":
        raise ValueError("LLM_PROVIDER doit être ollama ou groq.")

    settings = dict(
        model=os.getenv("OLLAMA_MODEL", "qwen3:1.7b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "8192")),
        temperature=0,
        num_predict=int(os.getenv("OLLAMA_NUM_PREDICT", "1024")),
        reasoning={"true": True, "false": False, "default": None}[
            os.getenv("OLLAMA_THINKING", "false")],
        client_kwargs={"timeout": 300.0},
    )
    trace.event("configuration", provider=provider, requested=settings, max_iterations=6,
                ollama_version=ollama_info(settings["base_url"], "/api/version"),
                models=ollama_info(settings["base_url"], "/api/tags"),
                loaded_before=ollama_info(settings["base_url"], "/api/ps"),
                model_info=ollama_info(settings["base_url"], "/api/show", {"model": settings["model"]}))
    class TracedOllama(ChatOllama):
        def _chat_params(self, messages, stop=None, **kwargs):
            params = super()._chat_params(messages, stop=stop, **kwargs)
            trace.event("llm_request", params=params)
            return params

    return TracedOllama(**settings)


def user_messages(queries, interactive):
    """Messages donnés en argument, puis, en mode interactif, saisis au clavier."""
    yield from queries
    while interactive:
        try:
            text = input("\nVous > ").strip()
        except EOFError:
            return
        if not text or text.lower() in ("quitter", "quit", "exit"):
            return
        yield text


def run_agent(queries, parser, trace, catalogue="complet", prompt="rosa", stop_on_failure=True,
              interactive=False):
    if not shutil.which("ros2"):
        parser.exit(1, "ROS2 manque : installer ROS2 et charger son setup.bash avant de lancer ROSA.\n")
    try:
        import rclpy  # noqa: F401
    except ImportError:
        parser.exit(1, "rclpy manque : charger ROS2 et utiliser un Python compatible avec son installation.\n")

    from robot_tools import (get_robot_position, move_for, reset_sequence,
                             get_obstacle_distances, get_robot_health, move_distance, rotate_angle)

    llm = create_llm(trace)
    agent = create_robot_agent(llm, [get_robot_position, move_for,
                                    get_obstacle_distances, get_robot_health,
                                    move_distance, rotate_angle], trace=trace,
                                    catalogue=catalogue, prompt=prompt,
                                    stop_on_failure=stop_on_failure)
    trace.event("agent_ready")
    history = []
    for turn, query in enumerate(user_messages(queries, interactive), 1):
        reset_sequence()  # un message utilisateur = une séquence
        trace.motion_failed = False
        if turn > 1:
            trace.event("turn_start", turn=turn, query=query)
            print(f"\nVous : {query}", flush=True)
        answer = agent.invoke(query, history)
        trace.event("answer", content=answer, turn=turn)
        if not answer or not answer.strip():
            raise RuntimeError("ROSA a retourné une réponse vide : exécution à examiner dans le journal.")
        print(answer, flush=True)
        if answer.startswith("An error occurred:"):
            raise SystemExit(1)
        history += [HumanMessage(content=query), AIMessage(content=answer)]


if __name__ == "__main__":
    main()
