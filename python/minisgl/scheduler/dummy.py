"""
Dummy scheduler backend for debugging purposes.

This backend simply echoes back the input tokens one by one,
without performing any actual model inference.
"""

from __future__ import annotations

import multiprocessing as mp
from typing import TYPE_CHECKING, List

from minisgl.message import (
    BaseBackendMsg,
    BaseTokenizerMsg,
    BatchBackendMsg,
    BatchTokenizerMsg,
    DetokenizeMsg,
    ExitMsg,
    UserMsg,
)
from minisgl.utils import ZmqPullQueue, ZmqPushQueue, init_logger

if TYPE_CHECKING:
    from minisgl.server.args import ServerArgs


def _unwrap_msg(msg: BaseBackendMsg) -> List[BaseBackendMsg]:
    """Unwrap a batch message into a list of individual messages."""
    if isinstance(msg, BatchBackendMsg):
        return msg.data
    return [msg]


def dummy_backend_worker(
    *,
    backend_addr: str,
    detokenizer_addr: str,
    backend_create_detokenizer_link: bool,
    ack_queue: mp.Queue[str] | None = None,
) -> None:
    """
    A dummy backend worker that echoes input tokens back as output.

    This is useful for debugging the tokenizer and frontend communication
    without requiring a full model backend.

    The dummy backend:
    1. Receives UserMsg from the tokenizer (containing input_ids)
    2. Echoes each input token back as DetokenizeMsg
    3. Marks the last token as finished

    Args:
        backend_addr: ZMQ address to receive messages from tokenizer
        detokenizer_addr: ZMQ address to send messages to detokenizer
        backend_create_detokenizer_link: Whether to create (bind) or connect to the detokenizer link
        ack_queue: Optional queue to signal readiness
    """
    logger = init_logger(__name__, "dummy_backend")

    recv_from_tokenizer = ZmqPullQueue(
        backend_addr,
        create=True,
        decoder=BaseBackendMsg.decoder,
    )
    send_to_detokenizer = ZmqPushQueue(
        detokenizer_addr,
        create=backend_create_detokenizer_link,
        encoder=BaseTokenizerMsg.encoder,
    )

    logger.info("Dummy backend initialized")
    if ack_queue is not None:
        ack_queue.put("Scheduler is ready")

    try:
        while True:
            # Receive messages from tokenizer
            raw_msg = recv_from_tokenizer.get()
            pending_msgs = _unwrap_msg(raw_msg)

            for msg in pending_msgs:
                if isinstance(msg, ExitMsg):
                    logger.info("Received exit message, shutting down...")
                    raise KeyboardInterrupt

                if isinstance(msg, UserMsg):
                    logger.debug(f"Received user msg: uid={msg.uid}, len={len(msg.input_ids)}")

                    # Echo each input token back as output
                    input_ids = msg.input_ids.tolist()
                    num_tokens = len(input_ids)

                    if num_tokens == 0:
                        # Empty input, just send finished
                        send_to_detokenizer.put(
                            DetokenizeMsg(uid=msg.uid, next_token=0, finished=True)
                        )
                        continue

                    # Send each token back, marking the last one as finished
                    replies: List[DetokenizeMsg] = []
                    for i, token_id in enumerate(input_ids):
                        is_last = i == num_tokens - 1
                        replies.append(
                            DetokenizeMsg(
                                uid=msg.uid,
                                next_token=int(token_id),
                                finished=is_last,
                            )
                        )

                    # Batch the replies if there are multiple
                    if len(replies) == 1:
                        send_to_detokenizer.put(replies[0])
                    else:
                        send_to_detokenizer.put(BatchTokenizerMsg(data=replies))

                    logger.debug(f"Echoed {num_tokens} tokens for uid={msg.uid}")
                else:
                    logger.warning(f"Unknown message type: {type(msg)}")

    except KeyboardInterrupt:
        logger.info("Dummy backend shutting down...")
    finally:
        recv_from_tokenizer.stop()
        send_to_detokenizer.stop()


def run_dummy_backend(args: ServerArgs, ack_queue: mp.Queue[str]) -> None:
    """Entry point for starting the dummy backend worker."""
    dummy_backend_worker(
        backend_addr=args.zmq_backend_addr,
        detokenizer_addr=args.zmq_detokenizer_addr,
        backend_create_detokenizer_link=args.backend_create_detokenizer_link,
        ack_queue=ack_queue,
    )

