import pytest
from dash import html, dcc
from src.interface.web_layout import build_layout
from src.interface.web_components import make_weight_row, make_loss_badge
from src.interface.web_state import init_state, DEFAULT_STATE

def test_build_layout_returns_div():
    """Test that the layout builder returns a valid Dash HTML Div."""
    layout = build_layout()
    assert isinstance(layout, html.Div)
    assert layout.id == "root"

def test_make_weight_row():
    """Test that weight rows are generated correctly."""
    row = make_weight_row(idx=0, value=0.5, gradient=0.1, show_grad=True)
    assert isinstance(row, html.Div)
    # Check that input exists
    input_field = row.children[1].children[0]
    assert isinstance(input_field, dcc.Input)
    assert input_field.value == 0.5

def test_make_loss_badge():
    """Test that the loss badge handles different loss values."""
    badge_excellent = make_loss_badge(0.005)
    assert isinstance(badge_excellent, html.Div)
    assert "Excellent" in str(badge_excellent.children[1].children)
    
    badge_bad = make_loss_badge(1.5)
    assert "Bad" in str(badge_bad.children[1].children)

def test_init_state_no_backend():
    """Test that the state initializes properly even without a backend connection."""
    state = init_state(None)
    assert isinstance(state, dict)
    assert state["loss_fn"] == "BinaryCrossEntropy"
    assert state["initialized"] is True
    assert len(state["layers"]) > 0  # Should fallback to default network
