import socket
from sim2sim.dog27.player import available_gui_port


def test_busy_port_selects_free_port_without_closing_existing_server():
    with socket.socket() as occupied:
        occupied.bind(('127.0.0.1',0));occupied.listen()
        preferred=occupied.getsockname()[1]
        selected=available_gui_port(preferred)
        assert selected!=preferred
        with socket.socket() as probe:
            probe.bind(('127.0.0.1',selected))
        with socket.create_connection(('127.0.0.1',preferred),timeout=1):
            connection,_=occupied.accept();connection.close()


def test_free_port_is_preserved():
    free=available_gui_port(0)
    assert available_gui_port(free)==free
