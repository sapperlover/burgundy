<?php
/**
 *------
 * BGA framework: © Gregory Isabelli <gisabelli@boardgamearena.com> & Emmanuel Colin <ecolin@boardgamearena.com>
 * CastlesOfBurgundy implementation by fafa (with a little help from Nick Baker) - in public domain (all rights abandoned)
 *
 * This code has been produced on the BGA studio platform for use on http://boardgamearena.com.
 * See http://en.boardgamearena.com/#!doc/Studio for more information.
 * -----
 * 
 * castlesofburgundy.action.php
 * CastlesOfBurgundy main action entry point
 */

class action_castlesofburgundy extends APP_GameAction {
  // Constructor: please do not modify
  public function __default() {
    if( self::isArg( 'notifwindow') ) {
      $this->view = "common_notifwindow";
      $this->viewArgs['table'] = self::getArg( "table", AT_posint, true );
    }
    else {
      $this->view = "castlesofburgundy_castlesofburgundy";
      self::trace( "Complete reinitialization of board game" );
    }
  }

  public function chooseBoard() {
    self::setAjaxMode();
    $boardNb = self::getArg( "boardNb", AT_alphanum, true );
    $this->game->chooseBoard( $boardNb );
    self::ajaxResponse();
  }

  public function chooseStartingCastle() {
    self::setAjaxMode();
    $estateId = self::getArg( "estateId", AT_posint, true );
    $this->game->chooseStartingCastle( $estateId );
    self::ajaxResponse();
  }

  public function undoSetupChoices() {
    self::setAjaxMode();
    $this->game->undoSetupChoices();
    self::ajaxResponse();
  }

  public function takeTile() {
    self::setAjaxMode();
    $tileId = self::getArg( "tileId", AT_posint, true );
    $dieChosen = self::getArg( "dieChosen", AT_posint, true );
    $discardedTile = self::getArg( "discardedTile", AT_int );
    $this->game->takeTile( $dieChosen, $tileId, $discardedTile );
    self::ajaxResponse();
  }

  public function buyTile() {
    self::setAjaxMode();
    $tileId = self::getArg( "tileId", AT_posint, true );
    $silvOrWorkers = self::getArg( "silvOrWorkers", AT_alphanum, true );
    $discardedTile = self::getArg( "discardedTile", AT_int );
    $this->game->buyTile( $tileId, $silvOrWorkers, $discardedTile );
    self::ajaxResponse();
  }

  public function placeTile() {
    self::setAjaxMode();
    $dieChosen = self::getArg( "dieChosen", AT_posint, true );
    $tileId = self::getArg( "tileId", AT_posint, true );
    $spaceId = self::getArg( "spaceId", AT_posint, true );
    $this->game->placeTile( $dieChosen, $tileId, $spaceId );
    self::ajaxResponse();
  }

  public function sellGoods() {
    self::setAjaxMode();
    $goodsId = self::getArg( "goodsId", AT_posint, true );
    $dieChosen = self::getArg( "dieChosen", AT_posint, true );
    $this->game->sellGoods( $dieChosen, $goodsId );
    self::ajaxResponse();
  }

  public function takeWorkers() {
    self::setAjaxMode();
    $dieChosen = self::getArg( "dieChosen", AT_posint, true );
    $this->game->takeWorkers( $dieChosen );
    self::ajaxResponse();
  }

  public function chooseDepot() {
    self::setAjaxMode();
    $depot1 = self::getArg( "depot1", AT_posint, true );
    $depot2 = self::getArg( "depot2", AT_int, true );
    $this->game->chooseDepot( $depot1, $depot2 );
    self::ajaxResponse();
  }

  public function chooseGoods() {
    self::setAjaxMode();
    $goods = self::getArg( "goods", AT_numberlist, true );
    // Kept as a number list because it will be used in a WHERE type IN () clause
    $this->game->chooseGoods( $goods );
    self::ajaxResponse();
  }

  public function endAction() {
    self::setAjaxMode();
    $this->game->endAction();
    self::ajaxResponse();
  }

  public function turnConfirmed() {
    self::setAjaxMode();
    $this->game->turnConfirmed();
    self::ajaxResponse();
  }

  public function undoTurn() {
    self::setAjaxMode();
    $this->game->undoTurn();
    self::ajaxResponse();
  }
}
  

