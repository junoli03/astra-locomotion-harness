from justastra.astra.agent import Actor
from justastra.v02.schema import action_schema, parse


class RecoveryActor(Actor):
    max_references = 5

    def __init__(self, config, context, references, cfg, prompt):
        super().__init__(config, context, references, cfg, prompt)
        self.schema = action_schema(cfg)

    def parse_response(self, raw):
        from astra_locomotion.transport import AstraError

        try:
            return parse(self.response_object(raw), self.cfg)
        except (ValueError, TypeError) as exc:
            raise AstraError("Invalid locomotion decision: " + str(exc)) from exc
