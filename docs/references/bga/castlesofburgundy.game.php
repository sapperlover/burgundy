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
  * castlesofburgundy.game.php
  * This is the main file for your game logic.
  *
  */

use Bga\GameFramework\Table;
use Bga\GameFramework\VisibleSystemException;

class CastlesOfBurgundy extends Table {
  // from material
  public array $pointsPerRegionSize ;
  public array $bonusTiles;
  public array $mainBoardSpaces;
  public array $tile;
  public array $scoringWithBuildingsTiles;
  public array $trsl;
  public array $cltTrsl;
  public array $tilesDrawnPerType;
  public array $estateSpaceIdByCoords;
  public array $estateSpacesCoords;
  public array $spaceDieValues;
  public array $spaceDieValuesBd14;
  public array $twoSidedBoards;
  public array $estateSpaces;

  // TODO check if these properties should just be variable in the function they are used
  public mixed $possibleMoves;
  public mixed $plBuildings;
  public mixed $occupiedSpaces;
  public mixed $sqlGoodsToMove;
  public mixed $sqlMarkedAsMoved;
  public mixed $goodsImage;
  public mixed $notifGoodsToMove;
  public mixed $zonesToRemove;
  public mixed $newScore;
  public mixed $tilesInRegion;

  function __construct() {
    // Your global variables labels:
    //  Here, you can assign labels to global variables you are using for this game.
    //  You can use any number of global variables with IDs between 10 and 99.
    //  If your game has options (variants), you also have to associate here a label to
    //  the corresponding ID in gameoptions.inc.php.
    // Note: afterwards, you can get/set the global variables with
    // getGameStateValue/setGameStateInitialValue/setGameStateValue
    parent::__construct();
    self::initGameStateLabels( array( 
      "phase" => 10,
      "round" => 11,
      "depot1" => 12, // used if a player must choose among goods when placing a ship (chooseGoods state)
      "depot2" => 13, // ditto
      "white_die" => 14,// For pleasure gardens
      "first_move_to_cancel_id" => 15,

      "setupOption" => 100,
      "editionOption" => 101,
      "seeOnlyConfirmedMoves" => 102,
    ) );
  }

    /*
        setupNewGame:
        
        This method is called only once, when a new game is launched.
        In this method, you must setup the game according to the game rules, so that
        the game is ready to be played.
    */
  protected function setupNewGame( $players, $options = array() ) {
    // Set the colors of the players with HTML color code
    // The number of colors defined here must correspond to the maximum number of players allowed for the game
    $gameinfos = self::getGameinfos();
    $default_colors = $gameinfos['player_colors'];

    // Create players
    // Note: if you added some extra field on "player" table in the database (dbmodel.sql), you can initialize it there.
    $sql = "INSERT INTO player (player_id, player_color, player_name) VALUES ";
    $values = array();
    foreach( $players as $player_id => $player ) {
      $color = array_shift( $default_colors );
      $values[] = "('".$player_id."','$color','".addslashes( $player['player_name'] )."')";
    }
    $sql .= implode( ',', $values );
    self::DbQuery( $sql );
    self::reattributeColorsBasedOnPreferences( $players, $gameinfos['player_colors'] );
    self::reloadPlayersBasicInfos();

    /************ Start the game initialization *****/

    // Init global values with their initial values
    self::setGameStateInitialValue( 'phase', 0 ); // It will be incremented in stNewPhase
    self::setGameStateInitialValue( 'round', 0 ); // ditto
    self::setGameStateInitialValue( 'depot1', 0 );
    self::setGameStateInitialValue( 'depot2', 0 );
    self::setGameStateInitialValue( 'white_die', 0 );// For pleasure gardens
    self::setGameStateInitialValue( 'first_move_to_cancel_id', 2 );

    // Init game statistics
    // (note: statistics used in this file must be defined in your stats.inc.php file)
    self::initStat( 'player', 'workers_action', 0 );
    self::initStat( 'player', 'sellGoods_action', 0 );
    self::initStat( 'player', 'takeTile_action', 0 );
    self::initStat( 'player', 'placeTile_action', 0 );
    self::initStat( 'player', 'boughtTiles', 0 );
    self::initStat( 'player', 'free_action', 0 );
    self::initStat( 'player', 'points_soldGoods', 0 );
    self::initStat( 'player', 'points_regions', 0 );
    self::initStat( 'player', 'points_animals', 0 );
    self::initStat( 'player', 'points_watchtowers', 0 );
    self::initStat( 'player', 'points_bonusTiles', 0 );
    self::initStat( 'player', 'points_knowledgeTiles', 0 );
    self::initStat( 'player', 'points_unsGoods', 0 );
    self::initStat( 'player', 'points_silverlings', 0 );
    self::initStat( 'player', 'points_workers', 0 );
    self::initStat( 'player', 'points_total', 0 );
    self::initStat( 'player', 'double_percentage', 0 );

    // Setup the initial game situation here

    $sql = "INSERT INTO goods (id,type) VALUES ";
    $values = array();
    for( $i=0 ; $i<=41 ; $i++ ) {
        $type = intdiv($i,7) + 1;
        $values[] = "($i,$type)";
    }
    $sql .= implode( ',', $values );
    self::DbQuery( $sql );

    // 3 goods tiles for each player
    $sqlImplode = array();
    $goodsTiles = range( 0, 41 );
    shuffle( $goodsTiles );
    foreach ( $players as $plId => $player ) {
        $receivedTypes = array();
        $sqlImplodeStorage = array();
        for ( $i=0;$i<3;$i++ ) {
            $id = array_pop( $goodsTiles );
            $type = intdiv($id,7) + 1;
            if ( in_array( $type, $receivedTypes ) ) {
              // This player already has a goods tile with this type (number), so
              // we place it in the same storage space
              $storageSpace = array_search( $type, $receivedTypes );
            }
            else {
              // This player doesn't have a goods tile with this number, so we
              // place it in an empty storage space
              $receivedTypes[] = $type;
              $storageSpace = count($receivedTypes)-1;
              $sqlImplodeStorage[] = "gds_stor_$storageSpace=$type";
            }
            $sqlImplode[] = "($id,$type,'storage',$storageSpace,NULL,$plId)";
        }
        self::DbQuery( "UPDATE player SET ".implode( ',', $sqlImplodeStorage ).
                        " WHERE player_id=$plId" );
    }
    self::DbQuery( "REPLACE INTO goods VALUES ". implode( ',', $sqlImplode ) );

    $sql = "INSERT INTO tiles VALUES ";
    $values = array();
    foreach( $this->tile as $tileId => $tile ) {
        $values[] = "($tileId,'".$tile['type']."','".$tile['subtype']."',".
                        $tile['sprite_pos'].",'draw','".$tile['drawType']."',NULL)";
    }
    $sql .= implode( ',', $values );
    self::DbQuery( $sql );

    $sql = "INSERT INTO bonus_tiles VALUES ";
    $values = array();
    foreach ( $this->bonusTiles as $bonTileId => $bonTile ) {
      $values[] = "($bonTileId,'".$bonTile['type']."',NULL)";
    }
    $sql .= implode( ',', $values );
    self::DbQuery( $sql );

    // according to player order, give them workers and place the order track discs
    $playerOrder = self::getCollectionFromDB( "SELECT player_id, player_no FROM player", true );
    $nbPlayers = count($playerOrder);
    foreach ( $playerOrder as $plId => $playerPos ) {
        $shipLevel = $nbPlayers+1-$playerPos;
        self::DbQuery( "UPDATE player SET ship_level=$shipLevel, nb_workers=$playerPos, ".
                        "ship_order=$playerPos WHERE player_id=$plId" );
    }

    $this->activeNextPlayer();

    /************ End of the game initialization *****/
    return \STATE_SETUP_VARIANT;
  }

    /*
        getAllDatas: 
        
        Gather all informations about current game situation (visible by the current player).
        
        The method is called each time the game interface is displayed to a player, ie:
        _ when the game starts
        _ when a player refreshes the game page (F5)
    */
  protected function getAllDatas() {
    $result = array();
    $current_player_id = self::getCurrentPlayerId();    // !! We must only return informations visible by this player !!
    $phase = self::getGameStateValue( 'phase' );

    // If current player is active OR if backup tables are empty (during setup choices, before 
    // first turn), we get datas from the real tables, else we get them from backup tables.
    if ( $current_player_id == self::getActivePlayerId()
        || self::getUniqueValueFromDB("SELECT COUNT(id) FROM goods_backup") == 0 ) {
      $activePlayer = true;
      $goodsTable = 'goods';
      $tilesTable = 'tiles';
      $playerTable = 'player';
      $bonTilesTable = 'bonus_tiles';
    }
    else {
      $activePlayer = false;
      $goodsTable = 'goods_backup';
      $tilesTable = 'tiles_backup';
      $playerTable = 'player_backup';
      $bonTilesTable = 'bonus_tiles_backup';
    }

    // Get information about players
    // If we ever add columns to get in this request, we must also add them to columns copied
    // in player_backup in fillTempTables().
    $sql = "SELECT player_id id, player_name, player_score score, board_nb, nb_workers, ".
            "nb_silverlings, ship_position, ship_level, die_1, die_2, die_1_used, die_2_used, ".
            "die_chosen, tile_in_storage_chosen, tile_bought, board_choice_1, board_choice_2, ".
            "score_ingame, freespaces FROM ".$playerTable;
    $result['players'] = self::getCollectionFromDB( $sql );
    foreach ( $result['players'] as $plId => &$player ) {
      // Possible boards are only for current player
      if ( $plId != $current_player_id ) {
        unset( $player['board_choice_1'] );
        unset( $player['board_choice_2'] );
        if ( $phase === '0' ) { // And during setup, board_nb also
          $player['board_nb'] = null;
        }
      }
      elseif ( $player['board_choice_1'] !== null ) {
        $player['bc1_estSp'] = $this->estateSpaces[ $player['board_choice_1'] ];
        $player['bc2_estSp'] = $this->estateSpaces[ $player['board_choice_2'] ];
      }

      $player['soldGoods'] = array_fill( 1, 6, 0 ); // For tooltip sold goods, will be filled later in getAllDatas()
      if ( $player['board_nb'] !== null && ( $phase>0 || $plId == $current_player_id ) ) { // During setup, don't send player estate to other players
        $player['estateSpaces'] = $this->estateSpaces[ $player['board_nb'] ];
      }
    }
    unset( $player );
    $result['shipOrder'] = self::getCollectionFromDB( "SELECT ship_order, player_id ".
                                                    "FROM $playerTable", true );

    // Gather all informations about current game situation
    $result['phase'] = $phase === '0' ? 0 : chr( 64 + $phase );
    $result['round'] = self::getGameStateValue( 'round' );
    $result['whiteDie'] = self::getGameStateValue( 'white_die' );
    $result['nbPlayers'] = count($result['players']);
    $result['b1stEdition'] = self::getGameStateValue( 'editionOption' ) == 1 ? true : false;
    $result['setupOption'] = self::getGameStateValue( 'setupOption' );
    $result['estSpCoords'] = $this->estateSpacesCoords;
    //$result['trsl'] = $this->trsl;

    $result['goods'] = self::getCollectionFromDB( "SELECT * FROM ".$goodsTable.
                                    " WHERE location NOT IN ('draw')" );
    // Number of sold goods
    foreach ( $result['goods'] as $goodsTile ) {
      if ( $goodsTile['location'] == 'sold' ) {
        $result['players'][$goodsTile['player_id']]['soldGoods'][$goodsTile['type']]++;
      }
    }

    if ( $phase !== '0' ) {
      $result['tiles'] = self::getCollectionFromDB( "SELECT * FROM ".$tilesTable.
                    " WHERE location IN ('mainboard','storage','estate','discardPl','discard')" );
    }
    elseif ( ! self::isSpectator() ) {
      // If phase == 0, don't send placed castles to other players
      $result['tiles'] = self::getCollectionFromDB( "SELECT * FROM ".$tilesTable.
                    " WHERE location='estate' AND player_id=$current_player_id" );
    }

    $result['bonusTiles'] = self::getCollectionFromDB( "SELECT * FROM ".$bonTilesTable );

    $stateName = $this->gamestate->getCurrentMainState()->name;
    if ( $stateName == 'gameEnd' ) {
      $scoreTable = self::initScoreTable();
      foreach ( $result['players'] as $plId => $player ) {
        $scoreTable['header'][$plId] = $player['player_name'];
        $scoreTable['inGame'][$plId] = $player['score_ingame'];
        $scoreTable['yellowTiles'][$plId] = self::getStat( 'points_knowledgeTiles', $plId );
        $scoreTable['unsoldGoods'][$plId] = self::getStat( 'points_unsGoods', $plId );
        $scoreTable['silverlings'][$plId] = self::getStat( 'points_silverlings', $plId );
        $scoreTable['workers'][$plId] = self::getStat( 'points_workers', $plId );
        $scoreTable['total'][$plId] = $player['score'];
        $scoreTable['freespaces'][$plId] = $player['freespaces'];
      }
      $onlyScores = $scoreTable['total'];
      array_shift( $onlyScores );
      $diffScores = array_values( $onlyScores );
      if ( count( $result['players'] ) === count( $diffScores ) ) {
        unset( $scoreTable['freespaces'] );
      }
      $result['scoreTable'] = $scoreTable;
    }

    if ( self::getGameStateValue('seeOnlyConfirmedMoves') == 2 ) {
      $canceledMovesIds = self::getObjectListFromDb("SELECT gamelog_move_id FROM gamelog ".
                                      "WHERE cob_canceled=1 ORDER BY 1", true);
      $result['canceledMovesIds'] = array_map('intval', $canceledMovesIds);
    }

    return $result;
  }

  function getGameProgression() {
    // This method is called each time we are in a game state with the "updateGameProgression"
    // property set to true, in our case, newRound (see states.inc.php).
    $phase = self::getGameStateValue('phase');
    if ( $phase === "0" ) {
      return 0;
    }
    $prevRoundNb = self::getGameStateValue('round');
    // getGameProgression is called at the BEGINNING of stNewRound, so the round global hasn't been updated yet
    $round = ( $prevRoundNb == 5 ) ? 1 : $prevRoundNb+1;
    return ($phase - 1) * 20 + ($round - 1) * 4;
  }


//////////////////////////////////////////////////////////////////////////////
//////////// Utility functions
////////////    

    /*
        In this space, you can put any utility methods useful for your game logic
    */

  function traceExportVar( $variable, $varName, $funcName ) {
    self::trace( "###### $funcName(): $varName is ".var_export( $variable, true)." " );
  }

  function getPart( $string, $i ) {
    $arr = explode( '_', $string );
    return $arr[$i];
  }

  function checkDie( $dieNb, $player ) {
    if ( ! in_array( $dieNb, array('0','1','2'), true ) ) {
      throw new BgaVisibleSystemException( "Wrong value for die number: ".$dieNb.". " );
    }
    if ( $dieNb !== '0' && $player['advantage'] !== null ) {
      throw new BgaVisibleSystemException( "Die number should be 0 (is ".$dieNb.") when advantage ".
                       "is not null (is ".$player['advantage']."). " );
    }
    if ( $dieNb == 1 && $player['die_1_used'] == 1
        || $dieNb == 2 && $player['die_2_used'] == 1 ) {
      throw new BgaVisibleSystemException( "You've already used die number ".$dieNb.". " );
    }
  }

  function getInterval( $dieNeeded, $dieValue ) {
    $small = min( $dieNeeded, $dieValue );
    $big = max( $dieNeeded, $dieValue );
    $interval = min( $big-$small, $small+6-$big );
    return $interval;
  }

  function plHasTile( $tileId, $plId ) {
    return ( self::getUniqueValueFromDB( "SELECT id FROM tiles WHERE id=$tileId AND player_id=$plId ".
                                    "AND location='estate'" ) === (string)$tileId );
  }

  function isBeginnerSetup() {
    return in_array( self::getGameStateValue('setupOption'), [2,6,7] );
  }

  function checkWorkers( $dieNeeded, $dieValue, $plId, $oldNbWorkers, $action, $tileToPlaceType=null, $playerTiles=null ) {
    $ret = ['bPossible' => true];
    $oldNbWorkers = (int)$oldNbWorkers;
    if ( $dieNeeded === $dieValue ) {
      $ret['wkNeeded'] = 0;
    }
    else {
      if ( $playerTiles == null ) {
        $playerTiles = self::getCollectionFromDB( "SELECT * FROM tiles ".
                                      "WHERE player_id=$plId AND location='estate'" );
      }
      $interval = self::getInterval ( $dieNeeded, $dieValue );
      if ( $action=='takeTile' && isset( $playerTiles['67'] )
        || $action=='addTile' && $tileToPlaceType=='building' && isset( $playerTiles['64'] )
        || $action=='addTile' && in_array($tileToPlaceType,array('ship','animal')) && isset( $playerTiles['65'] )
        || $action=='addTile'
                && in_array($tileToPlaceType,array('knowledge','castle','mine')) 
                && isset( $playerTiles['66'] ) 
          ) {
        $interval--;
      }
      if ( $interval > 0 ) {
        // knowledge tile 8 (id 63): 1 worker for 2 interval
        $ret['wkNeeded'] = ( isset( $playerTiles['63'] ) ) ? (int)ceil($interval/2) : $interval;
        if ( $ret['wkNeeded'] > $oldNbWorkers ) {
          $ret['bPossible'] = false;
        }
      }
      else {
        $ret['wkNeeded'] = 0;
      }
    }
    return $ret;
  }

  function checkWorkersAction( $dieNeeded, $dieValue, $plId, $oldNbWorkers, $action, $tileToPlaceType=null ) {
    $retCheckWorkers = self::checkWorkers( $dieNeeded, $dieValue, $plId, $oldNbWorkers, $action, $tileToPlaceType );
    if ( ! $retCheckWorkers['bPossible'] ) {
      throw new BgaUserException( sprintf( self::_("You don't have enough workers (%u needed)"), $retCheckWorkers['wkNeeded'] ) );
    }
    return $retCheckWorkers['wkNeeded'];
  }

  function checkDiscardedTile( $discardedTileId, $plId ) {
    $occupiedStorageSpaces = self::getCollectionFromDB( "SELECT * FROM tiles ".
                                    "WHERE player_id=$plId AND location='storage'" );
    if ( count($occupiedStorageSpaces) < 3 ) {
      throw new BgaVisibleSystemException( "Can't discard when less than three tiles in storage. " );
    }
    if ( ! array_key_exists( $discardedTileId, $occupiedStorageSpaces ) ) {
      $discardedTile = self::getObjectFromDB( "SELECT * FROM tiles WHERE id=$discardedTileId" );// Just to log more infos in the error message
      throw new BgaVisibleSystemException( "Error: this tile can't be discarded: locations is ".
                        $discardedTile['location']." and player_id is ".$discardedTile['player_id'].". " );
    }
    return $occupiedStorageSpaces[$discardedTileId];
  }

  function notifDiscard( $discardedTile, $plId, $plName ) {
    $logMessage = clienttranslate('${player_name} discards a tile to free a storage space: ${tileImage}');
    $notifArgs = array(
                      "plId" => $plId,
                      "player_name" => $plName,
                      "tileId" => $discardedTile['id'],
                      "tileImage" => self::getTileImage( $discardedTile ),
                    );
    self::logAndSendNotif( 'tileDiscarded', $notifArgs, $logMessage, $plId );
  }

  function getLogIntroDie( $advantage, $workersNeeded ) {
    if ( $advantage === null ) {
      $logIntro = '${dieImage}';
      if ( $workersNeeded ) {
        $logIntro .= ' ${workersImage}';
      }
      $logIntro .= ' ';
    }
    else {
      $logIntro = '';
    }
    return $logIntro;
  }

  function getTileImage( $tile ) {
    $tileName = ( $tile['type'] == 'building' ) ? $tile['subtype'] : $tile['type'];
    if ( $tile['id'] > 55 && $tile['id'] < 82 ) {
      // Yellow tile, so we add the number of this tile (from 1 to 26, we'll need to add some for expansions)
      $tileName .= ' '.($tile['id']-55);
    }
    return 'tile_'.$tile['sprite_pos'].'_'.$tileName;
  }

  function getStorageSpace( $plId ) {
    $occupiedStorageSpaces = self::getObjectListFromDB( "SELECT location_arg FROM tiles ".
                                    "WHERE player_id=$plId AND location='storage'", true );
    $i=0;
    $storageSpace = null;
    do {
      if ( ! in_array( $i, $occupiedStorageSpaces ) ) {
        $storageSpace = $i;
      }
      else {
      }
      $i++;
    } while ( $storageSpace === null && $i<3 );
    return $storageSpace;
  }

  function getAllAdjacentCoords( $coord ) {
    $adjSpacesCoords = array(
                        0 => array( 'x' => $coord['x']+1, 'y' => $coord['y'] ), // space to the right
                        60 => array( 'x' => $coord['x']+1, 'y' => $coord['y']+1 ), // bottom right
                        120 => array( 'x' => $coord['x'], 'y' => $coord['y']+1 ), // and so on clockwise
                        180 => array( 'x' => $coord['x']-1, 'y' => $coord['y'] ),
                        240 => array( 'x' => $coord['x']-1, 'y' => $coord['y']-1 ),
                        300 => array( 'x' => $coord['x'], 'y' => $coord['y']-1 ) );
    // Keep only the coords that are actually in the estate (by comparing with $this->estateSpaceIdByCoords)
    $adjSpaces = array();
    foreach ( $adjSpacesCoords as $adjCoord ) {
      if ( isset( $this->estateSpaceIdByCoords[$adjCoord['y']][$adjCoord['x']] ) ) {
        $adjSpaces[] = $this->estateSpaceIdByCoords[$adjCoord['y']][$adjCoord['x']];
      }
    }
    return $adjSpaces;
  }

  function getPlayerGoodsStorage( $plId ) {
    $allPlayerStorage = self::getObjectFromDB( "SELECT gds_stor_0, gds_stor_1, gds_stor_2 ".
                                    "FROM player WHERE player_id=$plId" );
    // We keep only storage spaces where there are goods (not null)
    return array_filter( $allPlayerStorage );
  }

  function updatePossibleTakeMoves( $player, $dieNb, $advantage, $playerTiles ) {
    // If advantage (castle, carpenter, church, market), $dieNb is 0
    $plId = $player['player_id'];
    $tilesOnMainBoard = self::getCollectionFromDB( "SELECT * FROM tiles WHERE location='mainboard' AND location_arg<24" );
    foreach ( $tilesOnMainBoard as $tileId => $tile ) {
      if ( $dieNb === 0 ) {
        $this->possibleMoves[$dieNb]['takeTile']['tiles'][$tileId] = 0; // Advantage: 0 workers needed. Or ['bPossible' => true, 'wkNeeded' => 0] ?
      }
      else {
        $depot = (int)ceil( ($tile['location_arg']+1) / 4 );
        $ret = self::checkWorkers( $depot, $player['die_'.$dieNb], $plId, $player['nb_workers'],
                                      'takeTile', null, $playerTiles);
        if ( $ret['bPossible'] ) {
            $this->possibleMoves[$dieNb]['takeTile']['tiles'][$tileId] = $ret['wkNeeded'];
            $this->possibleMoves[$dieNb]['takeTile']['depots'][$depot] = $ret['wkNeeded'];
        }
      }
    }
  }

  function updatePossibleSellMoves( $player, $dieNb, $advantage, $playerTiles ) {
    // If advantage (castle, warehouse), $dieNb is 0
    $plId = $player['player_id'];
    for ( $storage = 0; $storage <= 2; $storage++ ) {
      if ( $player['gds_stor_'.$storage] !== null ) {
        if ( $dieNb === 0 ) {
          $this->possibleMoves[$dieNb]['sellGoods'][$storage] = 0; // Advantage: 0 workers needed. Or ['bPossible' => true, 'wkNeeded' => 0] ?
        }
        else {
          $ret = self::checkWorkers( $player['gds_stor_'.$storage], $player['die_'.$dieNb], $plId,
                                  $player['nb_workers'], 'sellGoods', null, $playerTiles );
          if ( $ret['bPossible'] ) {
            $this->possibleMoves[$dieNb]['sellGoods'][$storage] = $ret['wkNeeded'];
          }
        }
      }
    }
  }

  function updatePossiblePlaceMoves( $player, $dieNb, $advantage, $playerTiles, $tileToTest ) {
    // If advantage (city hall, castle), $dieNb is 0
    $plId = $player['player_id'];
    $plHasKn1 = array_key_exists( '56', $playerTiles );
    $estateSpaces = $this->estateSpaces[ $player['board_nb'] ];
    $bSameBuildingCheckNeeded = ( $tileToTest['type'] == 'building' ) && ! $plHasKn1;
    if ( $bSameBuildingCheckNeeded && ! isset( $this->plBuildings ) ) {
      $this->plBuildings = self::getObjectListFromDB( "SELECT id, subtype, location_arg FROM tiles ".
                        "WHERE player_id=$plId AND location='estate' AND type='building'" );
    }
    // We create an empty array, so that even if there's no possible space for this tile, there will
    // still be an index for this tile in 'placeTile' array. If the client sees an empty array for a
    // tile (i.e. this tile is impossible to place), it will display a red cross instead of a question
    // mark.
    $this->possibleMoves[$dieNb]['placeTile'][$tileToTest['id']] = []; 
    $regionsWithSameBuilding = []; // filled only if this player doesn't have knowledge tile 1, will
                                    // be used to avoid wasting time processing spaces when not needed
    for ( $spaceId=0;$spaceId<=36;$spaceId++ ) {
      $space = $estateSpaces[$spaceId];
      // adj, color, free space, diff building, then die/workers
      if ( ! in_array( $space['region'], $regionsWithSameBuilding ) ) {
        $ret = self::possToPlace( $player, $dieNb, $advantage, $playerTiles, $tileToTest, $spaceId );
        if ( $ret['bPossible'] == false ) {
          if ( isset( $ret['regionWithSameBuilding'] ) ) {
            $regionsWithSameBuilding[] = $ret['regionWithSameBuilding'];
            // So that next spaces in the same region are not processed at all for this tile
          }
        }
        else {
          $this->possibleMoves[$dieNb]['placeTile'][$tileToTest['id']][$spaceId] = $ret['wkNeeded'];
        }
      }
    }
    //self::traceExportVar($this->possibleMoves,'this possibleMoves','updatePossiblePlaceMoves');//temp
  }

  // Besoin de : player avec id et board_nb, $tile avec type, subtype,
  function possToPlace ( $player, $dieNb, $advantage, $playerTiles, $tile, $spaceId ) {
    // If advantage (city hall, castle), $dieNb is 0
    $plId = $player['player_id'];
    $estateSpaces = $this->estateSpaces[ $player['board_nb'] ];
    $space = $estateSpaces[$spaceId];
    if ( ! isset( $this->occupiedSpaces ) ) {
      $this->occupiedSpaces = self::getObjectListFromDB( "SELECT location_arg FROM tiles ".
                                    "WHERE player_id=$plId AND location='estate'", true );
    }
    if ( $space['type'] === $tile['type']
            && !in_array( $spaceId, $this->occupiedSpaces )
            && self::isAdjToTile( $spaceId, $plId, $this->occupiedSpaces ) ) {
      // This space is not occupied, is adjacent to an occupied space, and its color matches
      // this tile's type. But if it's a building, we still need to verify if there's another
      // building of the same type in this space's region, except if this player has
      // knowledge tile 1
      if ( ( $tile['type'] == 'building' ) && ! isset( $playerTiles['56'] ) ) {
        if ( ! isset( $this->plBuildings ) ) {
          $this->plBuildings = self::getObjectListFromDB( "SELECT id, subtype, location_arg ".
                    "FROM tiles WHERE player_id=$plId AND location='estate' AND type='building'" );
        }
        foreach ( $this->plBuildings as $plBuilding ) {
          if ( $space['region'] === $estateSpaces[ $plBuilding['location_arg'] ][ 'region' ]
              && $tile['subtype'] === $plBuilding['subtype'] ) {
            // There's a building of the same type in this space's region, so we stop and return
            // this region's id, used when this method is called by updatePossiblePlaceMoves() to
            // avoid testing other spaces from the same region.
            return [ 'bPossible' => false, 'regionWithSameBuilding' => $space['region'] ];
          }
        }
      }
      // This tile can go on this space, but do the dice / workers allow it?
      if ( $advantage === null ) { // Expansion 5: or 'garden', in this case $dieValue = white die
        return self::checkWorkers( $space['dieValue'], $player['die_'.$dieNb], $plId, $player['nb_workers'], 'addTile', $tile['type'], $playerTiles );
      }
      else {
        // Advantage, so no workers needed
        return [ 'bPossible' => true, 'wkNeeded' => 0 ];
      }
    }
    else {
      return [ 'bPossible' => false ];
    }
  }

  function isAdjToTile( $spaceId, $plId, $occupiedSpaces ) {
    // Is there at least one tile adjacent to this space? (used to know if a player can place
    // a tile on this space)
    $spaceCoords = $this->estateSpacesCoords[$spaceId];
    $adjSpaces = self::getAllAdjacentCoords( $spaceCoords );
    foreach ( $adjSpaces as $adjSpace ) {
      if ( in_array( $adjSpace, $occupiedSpaces ) ) {
        return true;
      }
    }
    return false;
  }

  function getSpacesInRegion( $boardNb, $region ) {
    $spacesInRegion = array();
    foreach ( $this->estateSpaces[$boardNb] as $id => $space ) {
      if ( $space['region'] === $region ) {
        $spacesInRegion[] = $id;
      }
    }
    return $spacesInRegion;
  }

  function getSpacesOfType( $boardNb, $type ) {
    // Used to check if all spaces of a given color (type) have a tile on them (for color bonus tiles)
    $spacesOfType = array();
    foreach ( $this->estateSpaces[$boardNb] as $id => $space ) {
      if ( $space['type'] === $type ) {
        $spacesOfType[] = $id;
      }
    }
    return $spacesOfType;
  }

  function countSoldGoodsPerType( $goods, $plId ) {
    // For tooltip
    $numberOfGoods = array_fill( 1, 6, 0 );
    foreach ( $goods as $goodsTile ) {
      if ( $goodsTile['location'] == 'sold' && $goodsTile['player_id'] == $plId ) {
          $numberOfGoods[ $goodsTile['type'] ]++;
      }
    }
    return $numberOfGoods;
  }

  function moveGoodsToPlStorage( $goodsTile, $stSpace, $plId ) {
    $this->sqlGoodsToMove[] = "(".$goodsTile['id'].",".$goodsTile['type'].",'storage',".
                        $stSpace.",NULL,$plId)";
    $this->sqlMarkedAsMoved[] = "('goods',".$goodsTile['id'].")";
    $this->goodsImage[] = $goodsTile['type'];
    $this->notifGoodsToMove[] = array( 'id' => $goodsTile['id'],
                                  'depot' => $goodsTile['location_arg'],
                                  'zoneNb' => $goodsTile['zone_nb'],
                                  'stSpace' => $stSpace );
    // We also need to remove lines in depot_zones table for zones that have been
    // emptied. (This zone may not be empty yet, but it will be when all goods have
    // been processed. Duplicate values in $this->zonesToRemove will be
    // removed before DB query.)
    $this->zonesToRemove[] = "(depot=".$goodsTile['location_arg'].
                    " AND zone_nb=".$goodsTile['zone_nb'].")";
  }

  function moveAllGoods( $goodsInDepot, $playerStorage, $types, $plId ) {
    $newStorage = array(); // To map types and storage spaces, in order to move
                            // goods tiles to the correct space
    $space=0;
    foreach ( $types as $type ) {
      while ( isset( $playerStorage["gds_stor_".$space] ) ) {
        $space++;
      }
      if ( $space > 2 ) {
        throw new BgaVisibleSystemException( "Bug: no free space found for goods. " );
      }
      $newStorage[$type] = $space;
      self::DbQuery( "UPDATE player SET gds_stor_$space=$type WHERE player_id=$plId" );
      $space++;
    }
    // Now that we know where the goods tiles will go, we move them all
    foreach ( $goodsInDepot as $goodsTile ) {
      $stSpace = $newStorage[ $goodsTile['type'] ];
      self::moveGoodsToPlStorage( $goodsTile, $stSpace, $plId );
    }
  }

  function dbAndNotifMoveGoods( $plId, $depots ) {
    self::DbQuery( "REPLACE INTO goods VALUES ".implode( ',', $this->sqlGoodsToMove ) );
    self::DbQuery( "INSERT INTO moved_pieces VALUES ".implode(',', $this->sqlMarkedAsMoved ) );
    self::DbQuery( "DELETE FROM depot_zones WHERE ".
                    implode( ' OR ', array_unique($this->zonesToRemove) ) );
    $logMessage = clienttranslate( '${player_name} takes goods from depot(s) ${depots}: ${goodsImage}' );
    $notifArgs = array(
                        'plId' => $plId,
                        'player_name' => self::getActivePlayerName(),
                        'depots' => $depots,
                        'goodsTilesToMove' => $this->notifGoodsToMove,
                        'goodsImage' => 'goods_'.implode( '_', $this->goodsImage ),
                      );
    self::logAndSendNotif( 'goodsTaken', $notifArgs, $logMessage, $plId );
  }

  function logAndSendNotif( $notifType, $notifArgs, $logMessage, $plId ) {
    // WARNING: if we ever add a notif type that is sent during a player's turn, using this method to
    // send it to other players upon turn confirmation, we must not forget to add in JS this notif type to
    // the list of notif types for wich an ignore notif check is set (at the end of setupNotifications() )
    $jsonNotifArgs = json_encode($notifArgs);
    if ( ! $jsonNotifArgs ) {
      throw new BgaVisibleSystemException ( "Error during json encoding" );
    }
    // We insert this temp notif in DB even if "See only confirmed moves" option is set, because it
    // is used when a turn is confirmed to update stats only for confirmed moves.
    self::DbQuery( "INSERT INTO temp_notifs (notif_type,message,notif_args) VALUES ('$notifType',".
                    '"'.$logMessage.'",'. // log message is enclosed within double quote in this SQL query because it can contain apostrophes (single quote)
                    "'$jsonNotifArgs')" ); // $jsonNotifArgs is enclosed within single quote because it contains double quote characters
    if ( self::getGameStateValue('seeOnlyConfirmedMoves') != 2 ) {
      self::notifyPlayer( $plId, $notifType, $logMessage, $notifArgs );
    }
    else {
      self::notifyAllPlayers( $notifType, $logMessage, $notifArgs );
    }
  }

  function updateStatsEndOfTurn( $notifType, $notifArgs ) {
    switch ( $notifType ) {
      case "workersTaken":
        self::incStat( 1, 'workers_action', $notifArgs['plId'] );
        if ( $notifArgs['dieNb'] === '0' ) {
          self::incStat( 1, 'free_action', $notifArgs['plId'] );
        }
        break;
      case "goodsSold":
        self::incStat( 1, 'sellGoods_action', $notifArgs['plId'] );
        if ( $notifArgs['dieNb'] === '0' ) {
          self::incStat( 1, 'free_action', $notifArgs['plId'] );
        }
        $pts_soldGoods = self::getPlayersNumber() * count($notifArgs['soldGoods']);
        self::incStat( $pts_soldGoods, 'points_soldGoods', $notifArgs['plId'] );
        break;
      case "tileTakenToStorage":
        if ( $notifArgs['bTileBought'] === true ) {
          self::incStat( 1, 'boughtTiles', $notifArgs['plId'] );
        }
        else {
          self::incStat( 1, 'takeTile_action', $notifArgs['plId'] );
          if ( $notifArgs['dieNb'] === '0' ) {
            self::incStat( 1, 'free_action', $notifArgs['plId'] );
          }
        }
        break;
      case "tileAddedToEstate":
        self::incStat( 1, 'placeTile_action', $notifArgs['plId'] );
        //if ( $notifArgs['dieNb'] === null ) {
        if ( $notifArgs['dieNb'] === '0' ) {
          self::incStat( 1, 'free_action', $notifArgs['plId'] );
        }
        if ( isset( $notifArgs['bWatchtower'] ) ) {
          self::incStat( 4, 'points_watchtowers', $notifArgs['plId'] );
        }
        break;
      case "regionCompleted":
        self::incStat( $notifArgs['points'], 'points_regions', $notifArgs['plId'] );
        break;
      case "pointsForAnimals":
        self::incStat( $notifArgs['pointsForAnimals'], 'points_animals', $notifArgs['plId'] );
        break;
      case "bonusTile":
        self::incStat( $notifArgs['points'], 'points_bonusTiles', $notifArgs['plId'] );
        break;
    }
  }

  function initScoreTable() {
    return [
      'header'=>[0=>""],
      'inGame'=>[0=>clienttranslate("Points during game")],
      'yellowTiles'=>[0=>clienttranslate("Yellow tiles")],
      'unsoldGoods'=>[0=>clienttranslate("Unsold goods")],
      'silverlings'=>[0=>clienttranslate("Silver coins")],
      'workers'=>[0=>clienttranslate("Workers")],
      'total'=>[0=>clienttranslate("TOTAL")],
      'freespaces'=>[0=>clienttranslate("Empty estate spaces")],
    ];
  }

  function newTurn( $nextPlayer, $playerName ) {
    // Maybe this notification is not really needed...
    //self::notifyAllPlayers( 'newTurn', clienttranslate( 'New turn: ${player_name}' ),
    //                          array( 'player_name'=>$playerName ) );
    self::setFirstMoveToCancelId();
    $this->gamestate->changeActivePlayer( $nextPlayer );
    self::giveExtraTime( $nextPlayer );
  }

  function setFirstMoveToCancelId() {
    $moveId = self::getUniqueValueFromDB( "SELECT global_value FROM global WHERE global_id = 3" );
    self::setGameStateValue( 'first_move_to_cancel_id', $moveId + 1 );
  }

  function fillTempTables() {
    self::DbQuery( "INSERT INTO bonus_tiles_backup SELECT * FROM bonus_tiles" );
    self::DbQuery( "INSERT INTO tiles_backup SELECT * FROM tiles" );
    self::DbQuery( "INSERT INTO goods_backup SELECT * FROM goods" );
    self::DbQuery( "INSERT INTO depot_zones_backup SELECT * FROM depot_zones" );
    self::DbQuery( "INSERT INTO player_backup SELECT player_id, player_name, ship_order, ".
            "board_nb, gds_stor_0, gds_stor_1, gds_stor_2, nb_workers, nb_silverlings, ".
            "ship_position, ship_level, die_1, die_2, die_1_used, die_2_used, die_chosen, ".
            "tile_in_storage_chosen, tile_bought, board_choice_1, board_choice_2, ".
            "player_score, player_score_aux, hasKnowledge27, score_ingame, freespaces FROM player" );
  }

  function emptyTempTables() {
    self::DbQuery( "DELETE FROM bonus_tiles_backup" );
    self::DbQuery( "DELETE FROM tiles_backup" );
    self::DbQuery( "DELETE FROM goods_backup" );
    self::DbQuery( "DELETE FROM depot_zones_backup" );
    self::DbQuery( "DELETE FROM player_backup" );
    self::DbQuery( "DELETE FROM moved_pieces" );
    self::DbQuery( "DELETE FROM temp_notifs" );
  }

//////////////////////////////////////////////////////////////////////////////
//////////// Player actions
//////////// 

    /*
        Each time a player is doing some game action, one of the methods below is called.
        (note: each method below must match an input method in castlesofburgundy.action.php)
    */

  function chooseBoard( $boardNb ) { // $boardNb is alphanum
    self::checkAction( 'chooseBoard' );
    $plId = self::getCurrentPlayerId();
    $player = self::getObjectFromDB( "SELECT board_choice_1, board_choice_2, board_nb FROM player WHERE player_id=$plId" );
    // Checks:
    if ( $player['board_nb'] !== null ) {
      throw new BgaVisibleSystemException( "Your player board is already set " );
    }
    if ( $boardNb !== $player['board_choice_1'] && $boardNb !== $player['board_choice_2'] ) {
      throw new BgaVisibleSystemException( "Incorrect value for board number: $boardNb instead of ".
                      $player['board_choice_1']." or ".$player['board_choice_2'] );
    }

    self::DbQuery( "UPDATE player SET board_nb=$boardNb WHERE player_id=$plId" );
    self::notifyPlayer( $plId, 'playerEstate', '', [
                                                'plId' => $plId,
                                                'plEstSpaces' => $this->estateSpaces[$boardNb],
                                                'board_nb' => $boardNb,
                                                ] );
  }

  function chooseStartingCastle( $castleSpace ) {
    self::checkAction( 'chooseStartingCastle' );
    $plId = self::getCurrentPlayerId();
    $boardNb = self::getUniqueValueFromDB( "SELECT board_nb FROM player WHERE player_id=$plId" );
    if ( $boardNb === null ) {
      throw new BgaVisibleSystemException( "No player board defined " );
    }
    // Check if no castle already placed (maybe useless, in this case player should be inactive and checkAction)
    if ( self::getUniqueValueFromDB( "SELECT COUNT(id) FROM tiles WHERE player_id=$plId AND location='estate'" ) > 0 ) {
      throw new BgaVisibleSystemException( "You've already placed a castle " );
    }
    $castle = self::getObjectFromDB( "SELECT id, sprite_pos FROM tiles WHERE location_arg='castle' LIMIT 1" );
    if ( $this->estateSpaces[$boardNb][$castleSpace]['type'] != 'castle' ) {
      throw new BgaVisibleSystemException( "Invalid space id for a castle (board $boardNb, space $castleSpace) " );
    }

    self::DbQuery( "UPDATE tiles SET location='estate', location_arg=$castleSpace, player_id=$plId WHERE id=".$castle['id'] );
    self::notifyPlayer( $plId, 'startingCastleplaced', '', [ 'castle' => [
                                                                      'id' => $castle['id'],
                                                                      'sprite_pos' => $castle['sprite_pos'],
                                                                      'location' => 'estate',
                                                                      'location_arg' => $castleSpace,
                                                                      'player_id' => $plId,
                                                                    ] ] );
    $this->gamestate->setPlayerNonMultiactive( $plId, "castleChosen" );    
  }

  function undoSetupChoices() {
    $this->gamestate->checkPossibleAction( 'undoSetupChoices' );
    $plId = self::getCurrentPlayerId();
    $castleId = self::getUniqueValueFromDB( "SELECT id FROM tiles WHERE player_id=$plId AND type='castle'" );
    if ( $castleId ) {
      self::DbQuery( "UPDATE tiles SET location='draw', location_arg='castle', player_id=NULL WHERE id=$castleId" );
    }
    $setupOption = self::getGameStateValue('setupOption');
    if ( $setupOption == 1 ) {
      self::DbQuery( "UPDATE player SET board_nb=NULL WHERE player_id=$plId" );
      $possibleSpaces = false;
    }
    else {
      $boardNb = self::getUniqueValueFromDB( "SELECT board_nb FROM player WHERE player_id=$plId" );
      $spaceTypes = array_column( $this->estateSpaces[$boardNb], 'type' );
      $possibleSpaces = array_keys( $spaceTypes, 'castle' );
    }
    self::notifyPlayer( $plId, 'undoSetupChoices', '', [ 'castleId' => $castleId,
                                                        'possibleSpaces' => $possibleSpaces,
                                                      ] );
    $this->gamestate->setPlayersMultiactive( [$plId], '' );
  }

  function takeTile( $dieNb, $tileId, $discardedTileId ) {
    // WARNING: takeTile() and buyTile() are two separate functions because IMHO there are enough
    // differences in the code, but we must not forget to modify BOTH functions when needed
    self::checkAction( 'takeTile' );
    $plId = self::getActivePlayerId();
    $player = self::getNonEmptyObjectFromDB( "SELECT player_id, player_name, player_color, die_1, ".
        "die_1_used, die_2, die_2_used, nb_workers, advantage FROM player WHERE player_id=$plId" );
    $plName = $player['player_name'];
    $adv = $player['advantage'];
    $oldNbWorkers = $player['nb_workers'];
    $tile = self::getObjectFromDB( "SELECT * FROM tiles WHERE id=$tileId" );
    if ( $discardedTileId !== null ) {
      $discardedTile = self::checkDiscardedTile( $discardedTileId, $plId );
    }
    self::checkDie( $dieNb, $player );
    // Check if this tile is in a numbered depot
    if ( $tile['location'] != 'mainboard' || $tile['location_arg'] > 23 ) {
      throw new BgaVisibleSystemException( "Error: this tile can't be taken: locations is ".
                      $tile['location']." and location_arg is ".$tile['location_arg'].". " );
    }
    if ( $dieNb === '0' ) { // Expansion 5: && $adv != 'garden'
      // Check advantage (castle, market, church, carpenter (park?))
      if ( ! in_array( $adv, array('castle','carpenter','church','market') ) ) {
        throw new BgaVisibleSystemException( "Error: no die selected and wrong value for advantage: ".$adv );
      }
      $type = $tile['type'];
      if ( $adv != 'castle' && // Expansion 2: $adv!= 'park' &&
            (   ( $type == 'building' && $adv != 'carpenter' )
              || ( in_array( $type, array('mine','knowledge','castle') ) && $adv != 'church' )
              || ( ($type == 'ship' || $type == 'animal') && $adv != 'market' )
            )
          ) {
        throw new BgaUserException( sprintf( self::_("You can't take this tile type (%1\$s) with this advantage (%2\$s)"),
                                              $this->trsl[$type], $this->trsl[$adv] ) );
      }
      $workersNeeded = 0;
    }
    else {
      // Expansion: if pleasure garden, $dieValue = white die, else die value = player dieNb
      $dieValue = (int)$player[ 'die_'.$dieNb ];
      // Check die value and workers
      $depot = (int)ceil( ($tile['location_arg']+1) / 4 );
      $workersNeeded = self::checkWorkersAction( $depot, $dieValue, $plId, $oldNbWorkers, 'takeTile' );
      if ( $workersNeeded ) {
        $newNbWorkers = $oldNbWorkers - $workersNeeded;
      }
    }
    // Checks done.

    if ( $discardedTileId !== null ) {
      self::DbQuery( "UPDATE tiles SET location='discardPl' WHERE id=$discardedTileId" );
      self::DbQuery( "INSERT IGNORE INTO moved_pieces VALUES ('tile',$discardedTileId)" );
    }
    $storageSpace = self::getStorageSpace( $plId );
    if ( $storageSpace === null ) {
      throw new BgaVisibleSystemException( "no space left in storage and no tile discarded");
    }
    self::DbQuery( "INSERT IGNORE INTO moved_pieces VALUES ('tile',$tileId)" );
    self::DbQuery( "UPDATE tiles SET player_id=$plId, location='storage', ".
                    "location_arg=$storageSpace WHERE id=$tileId" );
    $sqlWorkers = isset($newNbWorkers) ? "nb_workers=$newNbWorkers, " : "";
    // If a die is selected, mark it as used, else an advantage was used so we reset it.
    $sqlDieOrAdv = ( $dieNb === '0' ) ? "advantage=NULL " : "die_".$dieNb."_used=1 ";
    self::DbQuery( "UPDATE player SET has_moved_this_turn=1, ".
                      $sqlWorkers.
                      $sqlDieOrAdv.
                      " WHERE player_id=$plId" );
    if ( $discardedTileId !== null ) {
      self::notifDiscard( $discardedTile, $plId, $plName );
    }
    $logIntro = self::getLogIntroDie( $adv, $workersNeeded );
    $logMessage = clienttranslate('${logIntro} ${player_name} takes a tile from the main board: ${tileImage}');
    $tileImage = self::getTileImage( $tile );
    $notifArgs = array(
                        "plId" => $plId,
                        "player_name" => $plName,
                        "tileId" => $tileId,
                        "tileImage" => $tileImage,
                        "logIntro" => ['log'=>$logIntro, 'args'=>[]],// args will be set a few lines below
                        "bTileBought" => false,
                        "storageSpace" => $storageSpace,
                        "dieNb" => $dieNb,
                      );
    if ( isset($newNbWorkers) ) { $notifArgs["newNbWorkers"] = $newNbWorkers; }
    if ( $adv === null ) {
      $notifArgs["logIntro"]["args"]["dieImage"] = "die_".$dieValue."_".$player['player_color'];
      if ( $workersNeeded ) {
        $notifArgs["logIntro"]["args"]["workersImage"] = 'workers_'.$workersNeeded;
      }
    }
    self::logAndSendNotif( 'tileTakenToStorage', $notifArgs, $logMessage, $plId );
    $this->gamestate->nextState( "nextAction" );
  }

  function buyTile( $tileId, $silvOrWorkers, $discardedTileId ) {
    // WARNING: takeTile() and buyTile() are two separate functions because IMHO there are enough
    // differences in the code, but we must not forget to modify BOTH functions when needed
    self::checkAction( 'buyTile' );
    $plId = self::getActivePlayerId();
    $player = self::getNonEmptyObjectFromDB( "SELECT player_id, player_name, board_nb, nb_workers, ".
                            "nb_silverlings, tile_bought FROM player WHERE player_id=$plId" );
    $plName = $player['player_name'];
    $tile = self::getObjectFromDB( "SELECT * FROM tiles WHERE id=$tileId" );
    $editionOption = self::getGameStateValue( "editionOption" );
    $plHasKn6 = self::plHasTile( "61", $plId );
    $stateName = $this->gamestate->getCurrentMainState()->name;
    $bAdvantageState = ( $stateName == 'advPlaceTile' || $stateName == 'castleAdvAction' );
    // Checks
    if ( $editionOption == 1 && $bAdvantageState ) {
      throw new BgaVisibleSystemException( "Impossible to buy during an action in 1st edition. " );
    }
    if ( $discardedTileId !== null ) {
      $discardedTile = self::checkDiscardedTile( $discardedTileId, $plId );
    }
    // Is this tile buyable?
    if ( $tile['location'] != 'mainboard' || ( $tile['location_arg'] < 24 && ! $plHasKn6 ) ) {
      throw new BgaVisibleSystemException( "You can't buy this tile. " );
    }
    if ( $player['tile_bought'] !== "0" ) {
      throw new BgaVisibleSystemException( "You have already bought a tile this turn. " );
    }
    if ( ( $editionOption == 1 || ! $plHasKn6 || $silvOrWorkers == 'silverlings' ) && $player['nb_silverlings'] < 2 ) {
      throw new BgaVisibleSystemException( "You don't have enough silver coins. " );
    }
    if ( $silvOrWorkers == 'workers' ) {
      if ( $editionOption != 2 || ! $plHasKn6 ) {
        throw new BgaVisibleSystemException( "You can't use workers. " );
      }
      elseif ( $player['nb_workers'] < 2 ) {
        throw new BgaVisibleSystemException( "You don't have enough workers. " );
      }
    }
    elseif ( $silvOrWorkers != 'silverlings' ) {
      throw new BgaVisibleSystemException( "Bad value for \$silvOrWorkers: ".$silvOrWorkers." " );
    }
    // Checks done.
    
    if ( $discardedTileId !== null ) {
      self::DbQuery( "UPDATE tiles SET location='discardPl' WHERE id=$discardedTileId" );
      self::DbQuery( "INSERT IGNORE INTO moved_pieces VALUES ('tile',$discardedTileId)" );
    }
    $storageSpace = self::getStorageSpace( $plId );
    if ( $storageSpace === null ) {
      throw new BgaVisibleSystemException( "no space left in storage and no tile discarded");
    }
    self::DbQuery( "INSERT IGNORE INTO moved_pieces VALUES ('tile',$tileId)" );
    self::DbQuery( "UPDATE tiles SET player_id=$plId, location='storage', ".
                    "location_arg=$storageSpace WHERE id=$tileId" );
    if ( $silvOrWorkers == 'workers' ) {
      $nbWorkers = $player['nb_workers'] - 2;
      $nbSilverlings = null;
      $sqlUpd = "nb_workers=$nbWorkers ";
      $logImage = 'workers_2';
    }
    else {
      $nbSilverlings = $player['nb_silverlings'] - 2;
      $nbWorkers = null;
      $sqlUpd = "nb_silverlings=$nbSilverlings ";
      $logImage = 'silverlings_2';
    }
    self::DbQuery( "UPDATE player SET has_moved_this_turn=1, tile_bought=1, ".$sqlUpd.
                    "WHERE player_id=$plId" );
    if ( $discardedTileId !== null ) {
      self::notifDiscard( $discardedTile, $plId, $plName );
    }
    $logMessage = clienttranslate('${silvOrWorkersImage} ${player_name} buys a tile: ${tileImage}');
    $tileImage = self::getTileImage( $tile );
    $notifArgs = array(
                    "plId" => $plId,
                    "player_name" => $plName,
                    "tileImage" => $tileImage,
                    "tileId" => $tileId,
                    "bTileBought" => true,
                    "storageSpace" => $storageSpace,
                    "nbSilverlings" => $nbSilverlings,
                    "nbWorkers" => $nbWorkers,
                    "silvOrWorkersImage" => $logImage,
                  );
    // If we were in an advantage state, we will stay in this state, so we must "manually" update
    // the list of possible moves given to the client by argAdvPlaceTile or argCastleAdvAction.
    if ( $bAdvantageState ) {
      $this->possibleMoves = [ 0 => [ 'placeTile'=>[] ] ];
      if ( $stateName == 'advPlaceTile' ) { $advantage = 'cityhall'; }
      if ( $stateName == 'castleAdvAction' ) { $advantage = 'castle'; }
      $playerTiles = self::getCollectionFromDB( "SELECT * FROM tiles WHERE player_id=$plId ".
                                              "AND location='estate'" );
      self::updatePossiblePlaceMoves( $player, 0, $advantage, $playerTiles, $tile );
      unset($this->plBuildings);
      $notifArgs['updPossMovesNewTile'] = $this->possibleMoves[0]['placeTile'][$tileId];
    }
    self::logAndSendNotif( 'tileTakenToStorage', $notifArgs, $logMessage, $plId );
    // What's next? Was this tile bought during an action? (before taking a tile with an
    // advantage, allowed in 2019 edition rule)
    if ( ! $bAdvantageState ) {
      $this->gamestate->nextState( "nextAction" );
    }
    // Else we stay in the same state.
  }

  function placeTile( $dieNb, $tileToPlaceId, $spaceId ) {
    self::checkAction( 'placeTile' );
    $plId = self::getActivePlayerId();
    $player = self::getNonEmptyObjectFromDB( "SELECT player_id, player_name, player_color, player_score, die_1, die_1_used, die_2, ".
            "die_2_used, board_nb, nb_workers, nb_silverlings, ship_position, ship_level, advantage FROM player WHERE player_id=$plId" );
    $currentAdv = $player['advantage'];
    $this->newScore = $player['player_score'];
    $editionOption = self::getGameStateValue( "editionOption" );
    $tilesInStorage = self::getCollectionFromDB( "SELECT * FROM tiles ".
                                    "WHERE player_id=$plId AND location='storage'" );
    // $tile will be assigned only after placeTileChecks(), because we're not sure yet that it's in $tilesInStorage
    $playerTiles = self::getCollectionFromDB( "SELECT * FROM tiles WHERE player_id=$plId ".
                                              "AND location='estate'" );
    $workersNeeded = self::placeTileChecks( $tilesInStorage, $tileToPlaceId, $spaceId, 
                                            $dieNb, $player, $playerTiles );
    $tile = $tilesInStorage[$tileToPlaceId]; // Can't assign this before checks
    $newNbWorkers = $player['nb_workers'] - $workersNeeded;

    // Everything's ok, so now we place this tile
    self::DbQuery( "INSERT IGNORE INTO moved_pieces VALUES ('tile',$tileToPlaceId)" );
    self::DbQuery( "UPDATE tiles SET location='estate', ".
                    "location_arg=$spaceId WHERE id=$tileToPlaceId" );
    unset( $this->occupiedSpaces );
    unset( $this->plBuildings );
    $pointsForRegion = self::checkRegionFinished( $player, $spaceId );
    if ( $pointsForRegion ) {
      $bonusTile = self::bonusTile( $player, $tile );
    }

    // Special things to do depending on placed tile type
    $newAdv = 'NULL';
    $nextState = 'nextAction';
    switch ( $tile['subtype'] ) {
      case 'warehouse':
        // Check if this player has goods to sell
        $goodsInStorage = self::getObjectListFromDB( "SELECT id FROM goods ".
                                "WHERE location='storage' AND player_id=$plId" );
        if ( count($goodsInStorage) !== 0 ) {
          $newAdv = "'warehouse'";
          $advMessage = clienttranslate('${player_name} can sell goods without using a die');
          $nextState = 'advSellGoods';
        }
        // else display message "pl doesn't have goods to sell"? No, better not have too much log messages.
        break;
      case 'carpenter':
        // Check if it's possible to take a building
        $nbBuildings = self::getUniqueValueFromDB( "SELECT COUNT(id) FROM tiles ".
                        "WHERE location='mainboard' AND location_arg<24 AND type='building'" );
        if ( $nbBuildings > 0 ) {
          $newAdv = "'carpenter'";
          $advMessage = clienttranslate('${player_name} can take a building (beige) tile from any numbered depot without using a die');
          $nextState = 'advTakeTile';
        } // else log message to say it's impossible?
        break;
      case 'church':
        // Check if it's possible to take a mine, knowledge or castle tile
        $nbTiles = self::getUniqueValueFromDB( "SELECT COUNT(id) FROM tiles WHERE location='mainboard' ".
                        "AND location_arg<24 AND type IN ('mine','knowledge','castle')" );
        if ( $nbTiles > 0 ) {
          $newAdv = "'church'";
          $advMessage = clienttranslate('${player_name} can take a mine, yellow or castle tile from any numbered depot without using a die');
          $nextState = 'advTakeTile';
        } // else log message to say it's impossible?
        break;
      case 'market':
        // Check if it's possible to take a ship or animal tile
        $nbTiles = self::getUniqueValueFromDB( "SELECT COUNT(id) FROM tiles WHERE location='mainboard' ".
                        "AND location_arg<24 AND type IN ('ship','animal')" );
        if ( $nbTiles > 0 ) {
          $newAdv = "'market'";
          $advMessage = clienttranslate('${player_name} can take a ship or animal tile from any numbered depot without using a die');
          $nextState = 'advTakeTile';
        } // else log message to say it's impossible?
        break;
      case 'boardinghouse':
        $newNbWorkers += 4;
        break;
      case 'cityhall':
        $newAdv = "'cityhall'";
        $advMessage = ($editionOption==1) ?
                clienttranslate('${player_name} can add a tile to their estate without using a die')
                : clienttranslate('${player_name} can add a tile to their duchy without using a die');
        $nextState = 'townHallPlaced';
        break;
      case 'bank':
        $nbSilverlings = $player['nb_silverlings']+2;
        break;
      case 'watchtower':
        $this->newScore += 4;
        $bWatchtower = true;
        break;
      case 'castle':
        $newAdv = "'castle'";
        $advMessage = clienttranslate('${player_name} can take an action without using a die');
        $nextState = 'castleAdvAction';
        break;
      case 'ship':
        // Move this player's turn order disc (ship_position and ship_level)
        $oldPos = $player['ship_position'];
        $oldLevel = $player['ship_level'];
        $newPos = $oldPos + 1;
        $maxShipLevel = self::getUniqueValueFromDB( "SELECT MAX(ship_level) ".
                                        "FROM player WHERE ship_position=$newPos" );
        $newLevel = $maxShipLevel + 1;// if no disc is on $newPos, $maxShipLevel is null, null+1=1
        // 2nd expansion: if ship_position = $newPos, raise ship_level of owner of kn tile 27
        // ("sequential order") and lower active player's new level
        // $kn27pl = self::getObjectFromDB( "SELECT player_id, ship_position FROM player WHERE hasKnowledge27=1" );
        // if ( $kn27pl && $kn27pl['ship_position'] == $newPos ) {
        //     $kn27level = $newLevel--;
        //     $sqlKn27NewLevel = ", ship_level=$kn27level";
        // }
        self::DbQuery( "UPDATE player SET ship_position=$newPos, ship_level=$newLevel WHERE player_id=$plId" );
        $turnOrderUpdate = array( "oldPos" => $oldPos, "oldLevel" => $oldLevel,
                                "newPos" => $newPos, "newLevel" => $newLevel );
        self::DbQuery( "UPDATE player SET ship_level=ship_level-1 ". // 
                        "WHERE ship_position=$oldPos AND ship_level>$oldLevel" );
        // Now we can update ship_order
        $playersPos = self::getCollectionFromDB( "SELECT player_id, ship_position, ship_level FROM player" );
        $shipOrder = 1;
        for ( $pos=6; $pos>=0; $pos-- ) {
          for ( $lev=4; $lev>=1; $lev-- ) {
            foreach ( $playersPos as $plPosId => $pl ) {
              if ( $pl['ship_position'] == $pos && $pl['ship_level'] == $lev ) {
                    if ( $plPosId == $plId ) {
                      $newTurnOrder = $shipOrder;
                    }
                    self::DbQuery( "UPDATE player SET ship_order=".$shipOrder++." WHERE player_id=$plPosId " );
                    // 2nd expansion: insert $sqlKn27NewLevel if needed, and add notification arg
              }
            }
          }
        }

        // Check if there are goods that can be taken, to determine next state
        $typesInDepot = self::getObjectListFromDB( "SELECT type FROM goods WHERE location='main_depot'", true );
        if ( count($typesInDepot) > 0 ) {
          $typesInPlStorage = self::getObjectFromDB( "SELECT gds_stor_0, gds_stor_1, gds_stor_2 FROM player WHERE player_id=$plId" );
          if ( in_array( null, $typesInPlStorage )
              || count( array_intersect( $typesInDepot, $typesInPlStorage ) ) !== 0 ) {
            // At least one goods tile can be taken, so we go to chooseDepot state
            $nextState = 'shipPlaced';
          }
          else {
            $noGoodsMessage = clienttranslate("\${player_name} doesn't take any goods: no place left in player storage");
          }
        }
        else {
          $noGoodsMessage = clienttranslate("\${player_name} doesn't take any goods: no goods in depots");
        }
        break;
      case 'chicken':
      case 'cow':
      case 'pig':
      case 'sheep':
        // Expansion 2 : if goats test all animal types, else ->
        $pointsForAnimals = 0;
        $ptsKn7 = 0;
        $plHasKn7 = isset( $playerTiles['62'] );
        foreach ( $this->tilesInRegion as $tInRegId => $tInReg ) {
          if ( $tInReg['subtype'] == $tile['subtype'] ) {
            $pointsForAnimals += $this->tile[$tInRegId]['nbAnimal'];
            if ( $plHasKn7 ) {
              // knowledge tile 7: 1 more point for each tile. We don't increment $pointsForAnimals
              // on the fly, we keep track of the total of points made with knowledge tile 7, to
              // display it later in the game log.
              $ptsKn7++;
            }
          }
        }
        $pointsForAnimals += $ptsKn7;
        $this->newScore += $pointsForAnimals;
        break;
      // 2nd expansion: knowledge 27, raise disc if needed, and set player hasKnowledge27 to 1
    }

    $sqlSilverlings = isset($nbSilverlings) ? "nb_silverlings=$nbSilverlings, " : "";
    // Update die_used in DB only for a standard action, not for
    // an advantage provided by a castle or city hall
    $sqlDie = ($currentAdv === NULL) ? "die_".$dieNb."_used=1, " : "";
    $this->bga->playerScore->set($plId, $this->newScore, null);
    self::DbQuery( "UPDATE player SET has_moved_this_turn=1, ".
                      "nb_workers=$newNbWorkers, ".
                      $sqlSilverlings.
                      $sqlDie.
                      "advantage=$newAdv WHERE player_id=$plId" );
    //self::DbQuery( "DELETE FROM temp_possible_spaces" );
    $logIntro = self::getLogIntroDie( $currentAdv, $workersNeeded );
    $logMessage = ($editionOption==1) ?
                    clienttranslate('${logIntro} ${player_name} adds a tile to their estate: ${tileImage}')
                    : clienttranslate('${logIntro} ${player_name} adds a tile to their duchy: ${tileImage}');
    $tileImage = self::getTileImage( $tile );
    $notifArgs = array(
                    "plId" => $plId,
                    "player_name" => $player['player_name'],
                    "logIntro" => ['log'=>$logIntro, 'args'=>[]],// args will be set a few lines below
                    "plColor" => $player['player_color'],
                    "tileId" => $tileToPlaceId,
                    "tileImage" => $tileImage,
                    "spaceId" => $spaceId,
                    "dieNb" => $dieNb,
                  );
    if ( $newNbWorkers != $player['nb_workers'] ) { $notifArgs["newNbWorkers"] = $newNbWorkers; }
    if ( isset($nbSilverlings) ) { $notifArgs["nbSilverlings"] = $nbSilverlings; }
    if ( $this->newScore != $player['player_score'] ) { $notifArgs["score"] = $this->newScore; }
    if ( isset($bWatchtower) ) {
      $notifArgs["bWatchtower"] = true; // Only for stats in updateStatsEndOfTurn()
    }
    if ( isset($bonusTile) ) { $notifArgs["bonusTile"] = $bonusTile['id']; }
    if ( isset($turnOrderUpdate) ) { $notifArgs["turnOrderUpdate"] = $turnOrderUpdate;
                                    $notifArgs["newTurnOrder"] = $newTurnOrder;
                                    }
    if ( $currentAdv === null ) {
      $notifArgs["logIntro"]["args"]["dieImage"] = "die_".$player['die_'.$dieNb]."_".$player['player_color'];
      if ( $workersNeeded ) {
        $notifArgs["logIntro"]["args"]["workersImage"] = 'workers_'.$workersNeeded;
      }
    }
    self::logAndSendNotif( 'tileAddedToEstate', $notifArgs, $logMessage, $plId );
    if ( isset($bWatchtower) ) {
      self::logAndSendNotif( 'watchtowerPoints',
                      array("plId" => $plId,"player_name" => $player['player_name']),
                      clienttranslate('${player_name} gets 4 points for placing a watchtower'),
                      $plId );
    }
    if ( isset( $pointsForAnimals ) ) {
      $ptsAnLogMessage = $ptsKn7 > 0 ?
              clienttranslate('${player_name} gets ${pointsForAnimals} points for animals, including ${ptsKn7} point(s) with yellow tile 7') :
              clienttranslate('${player_name} gets ${pointsForAnimals} points for animals');
      self::logAndSendNotif( 'pointsForAnimals',
                              array("plId" => $plId, // Needed for stats
                                    "player_name" => $player['player_name'],
                                    "pointsForAnimals" => $pointsForAnimals,
                                    "ptsKn7" => $ptsKn7,
                                    ),
                              $ptsAnLogMessage,
                              $plId );
    }
    if ( $pointsForRegion ) { // == 0 (false) if no region was finished
      self::logAndSendNotif( 'regionCompleted',
                      array("plId" => $plId,"player_name" => $player['player_name'],"points" => $pointsForRegion),
                      clienttranslate('${player_name} completes a region: ${points} points'),
                      $plId );
    }
    if ( ! empty( $bonusTile ) ) {
      self::logAndSendNotif( 'bonusTile',
                      array("plId" => $plId,"player_name" => $player['player_name'],"points" => $bonusTile['points']),
                      clienttranslate('${player_name} gets a bonus tile for completing a color: ${points} points'),
                      $plId );
    }
    if ( $newAdv !== 'NULL' ) {
      self::logAndSendNotif( 'advantage',
                              array( "plId"=> $plId, "player_name" => $player['player_name'] ),
                              $advMessage, $plId );
    }
    if ( isset( $noGoodsMessage ) ) {
      self::logAndSendNotif( 'noGoodsTaken',
                      array("plId" => $plId,"player_name" => $player['player_name']),
                      $noGoodsMessage,
                      $plId );
    }
    $this->gamestate->nextState( $nextState );
  }

  function placeTileChecks( $tilesInStorage, $tileToPlaceId, $spaceId, $dieNb, $player, $playerTiles ) {
    $adv = $player['advantage'];
    if ( ! isset( $tilesInStorage[ $tileToPlaceId ] ) ) {
      throw new BgaVisibleSystemException( "This tile is not in your storage." );
    }
    $tile = $tilesInStorage[ $tileToPlaceId ];
    self::checkDie( $dieNb, $player );
    if ( $dieNb==='0' && $adv!='castle' && $adv!='cityhall' ) {// Exp. 5: 'garden', Exp. 2: 'park'
      throw new BgaVisibleSystemException( "Wrong value for advantage in placeTile()." );
    }
    $ret = self::possToPlace( $player, $dieNb, $adv, $playerTiles, $tile, $spaceId );
    if ( ! $ret['bPossible'] ) {
      if ( isset( $ret['wkNeeded'] ) ) {
        throw new BgaUserException( sprintf( self::_("You don't have enough workers (%u needed)"), $ret['wkNeeded'] ) );
      }
      else {
        throw new BgaVisibleSystemException( "Not possible to place this tile on this space." );
      }
    }
    return $ret['wkNeeded'];
  }

  function checkRegionFinished( $player, $spaceId ) {
    $region = $this->estateSpaces[ $player['board_nb'] ][ $spaceId ][ 'region' ];
    $spacesInRegion = self::getSpacesInRegion( $player['board_nb'], $region );
    // In $this and not only local because it can be used later in placeTile for counting animal points
    $this->tilesInRegion = self::getCollectionFromDB( "SELECT * FROM tiles WHERE player_id=".
            $player['player_id']." AND location='estate' AND location_arg IN (".
            implode(',', $spacesInRegion).")" );
    $nbInRegion = count($this->tilesInRegion);
    if ( count($spacesInRegion) === $nbInRegion ) {
      // Region complete, points scored
      $pointsForRegion = $this->pointsPerRegionSize[$nbInRegion] + (6-self::getGameStateValue('phase'))*2;
      $this->newScore += $pointsForRegion;
      return $pointsForRegion;
    }
    else {
      return 0;
    }
  }

  function bonusTile( $player, $tile ) {
    $bonusAvailable = self::getObjectListFromDB( "SELECT id FROM bonus_tiles ".
                    "WHERE type='".$tile['type']."' AND location IS NULL", true );
    if ( count($bonusAvailable) !== 0 ) {
      $spacesOfType = self::getSpacesOfType( $player['board_nb'], $tile['type'] );
      $tilesInColor = self::getCollectionFromDB( "SELECT * FROM tiles ".
                    "WHERE player_id=".$player['player_id']." AND location='estate' ".
                    "AND location_arg IN (".implode(',', $spacesOfType).")" );
      if ( count($spacesOfType) == count($tilesInColor) ) {
        $nbPlayers = self::getPlayersNumber();
        $bonTileId = min($bonusAvailable);
        $pointsForBonusTile = $nbPlayers;
        if ( $bonTileId < 6 ) { // Large bonus tile (1st player to complete this color)
          $pointsForBonusTile += 3;
        }
        $this->newScore += $pointsForBonusTile;
        self::DbQuery( "UPDATE bonus_tiles SET location=".$player['player_id']." WHERE id=$bonTileId" );
        self::DbQuery( "INSERT IGNORE INTO moved_pieces VALUES ('bonusTile',$bonTileId)" );
        return [ 'id' => $bonTileId, 'points' => $pointsForBonusTile ];
      }
    }
    return null;
  }

  function sellGoods( $dieNb, $goodsId ) {
    self::checkAction( 'sellGoods' );
    $plId = self::getActivePlayerId();
    $player = self::getObjectFromDB( "SELECT player_name, player_score, player_color, ".
        "nb_workers, nb_silverlings, die_1, die_1_used, die_2, die_2_used, advantage ".
        "FROM player WHERE player_id=$plId" );
    $adv = $player['advantage'];
    $oldNbWorkers = $player['nb_workers'];
    $goodsInStorage = self::getCollectionFromDB( "SELECT id, type, location_arg ".
                    "FROM goods WHERE player_id=$plId AND location='storage'" );
    $plTiles = self::getObjectListFromDB( "SELECT id FROM tiles ".
                                    "WHERE location='estate' AND player_id=$plId", true );
    // Checks
    if ( !array_key_exists( $goodsId, $goodsInStorage ) ) {
      throw new BgaVisibleSystemException( "This goods tile is not in your storage." );
    }
    $soldType = (int)$goodsInStorage[$goodsId]['type'];
    self::checkDie( $dieNb, $player );
    if ( $dieNb === '0' ) { // Expansion 5: && $adv != 'garden'
      // Check advantage (warehouse, castle)
      if ( ! in_array( $adv, array('castle','warehouse') ) ) { // Expansion 2: ,'park'
        throw new BgaVisibleSystemException( "Error: no die selected and wrong value for advantage: ".$adv );
      }
      $workersNeeded = 0;
    }
    else {
      // Expansion 5: if $adv == 'garden" $dieValue = white die, else player dieNb
      $dieValue = (int)$player[ 'die_'.$dieNb ];
      $workersNeeded = self::checkWorkersAction( $soldType, $dieValue, $plId, $oldNbWorkers, 'sellGoods' );
      if ( $workersNeeded ) {
        $newNbWorkers = $oldNbWorkers - $workersNeeded;
      }
    }
    // Checks done.

    $storageZoneNb = $goodsInStorage[$goodsId]['location_arg'];
    $soldGoods = array();
    $sqlMarkedAsMoved = array();
    foreach ( $goodsInStorage as $goodsTile ) {
      if ( $goodsTile['type'] == $soldType ) {
        $soldGoods[] = $goodsTile['id'];
        $sqlMarkedAsMoved[] = "('goods',".$goodsTile['id'].")";
      }
    }
    $points = self::getPlayersNumber() * count($soldGoods);
    $newScore = $player['player_score'] + $points;
    $newSilverlings = $player['nb_silverlings'] + 1;
    if ( in_array( 58, $plTiles ) ) { // knowledge tile 3 => +1 silverling
      $newSilverlings++;
    }
    if ( in_array( 59, $plTiles ) ) { // knowledge tile 4 => +1 worker
      $newNbWorkers = isset($newNbWorkers) ? $newNbWorkers+1 : $oldNbWorkers+1;
    }
    self::DbQuery( "INSERT IGNORE INTO moved_pieces VALUES ".implode(',', $sqlMarkedAsMoved ) );
    self::DbQuery( "UPDATE goods SET location='sold', location_arg=NULL ".
                    "WHERE id IN (".implode(',', $soldGoods).")" );
    // If a die is selected, mark it as used, else an advantage was used so we reset it.
    $sqlDieOrAdv = ($dieNb === '0') ? "advantage=NULL, " : "die_".$dieNb."_used=1, ";
    $sqlWorkers = isset($newNbWorkers) ? "nb_workers=".$newNbWorkers.", " : "";
    $this->bga->playerScore->set($plId, $newScore, null);
    self::DbQuery( "UPDATE player SET has_moved_this_turn=1, ".
                      $sqlDieOrAdv.
                      $sqlWorkers.
                      "gds_stor_$storageZoneNb=NULL, ".
                      "nb_silverlings=$newSilverlings WHERE player_id=$plId" );
    $logIntro = self::getLogIntroDie( $adv, $workersNeeded );
    $logMessage = clienttranslate('${logIntro} ${player_name} sells goods for ${nbPoints} points: ${goodsImage}');
    // Data to fill sold goods tooltip:
    $allSoldGoods = self::getCollectionFromDB( "SELECT * FROM goods WHERE location='sold' AND player_id=$plId" );
    $nbAllSoldGoodsPerType = self::countSoldGoodsPerType( $allSoldGoods, $plId );
    $notifArgs = array(
                        "plId"=> $plId,
                        "player_name" => $player['player_name'],
                        "logIntro" => ['log'=>$logIntro, 'args'=>[]],// args will be set a few lines below
                        "plColor" => $player['player_color'],
                        "nbPoints"=> $points,
                        "score"=> $newScore,
                        "silverlings"=> $newSilverlings,
                        "soldGoods" => $soldGoods,
                        "nbAllSoldGoodsPerType" => $nbAllSoldGoodsPerType,
                        "goodsImage" => 'goods'.str_repeat( '_'.$soldType, count($soldGoods) ),
                        "storageZoneNb" => $storageZoneNb,
                        "dieNb" => $dieNb,
                      );
    if ( isset($newNbWorkers) ) { $notifArgs["newNbWorkers"] = $newNbWorkers; }
    if ( $adv === null ) {
      $notifArgs["logIntro"]["args"]["dieImage"] = "die_".$dieValue."_".$player['player_color'];
      if ( $workersNeeded ) {
        $notifArgs["logIntro"]["args"]["workersImage"] = 'workers_'.$workersNeeded;
      }
    }
    self::logAndSendNotif( 'goodsSold', $notifArgs, $logMessage, $plId );
    $this->gamestate->nextState( "nextAction" );
  }

  function takeWorkers( $dieNb ) {
    self::checkAction( 'takeWorkers' );
    $plId = self::getActivePlayerId();
    $player = self::getObjectFromDB( "SELECT player_name, player_color, die_1, die_1_used, ".
                            "die_2, die_2_used, nb_workers, nb_silverlings, advantage ".
                            "FROM player WHERE player_id=$plId" );
    $adv = $player['advantage'];
    $plTiles = self::getObjectListFromDB( "SELECT id FROM tiles WHERE location='estate' AND player_id=$plId", true );
    self::checkDie( $dieNb, $player );
    if ( $dieNb === '0' ) {
      if ( ! in_array( $adv, array('castle','garden') ) ) {
        throw new BgaVisibleSystemException( "Error: no die selected and wrong value for advantage: ".$adv );
      }
    }
    else {
      $dieValue = (int)$player[ 'die_'.$dieNb ]; // used to display a die image in the game log
    }
    $nbWorkers = $player['nb_workers'] + 2;
    if ( in_array( 68, $plTiles ) ) { // knowledge tile 13: 1 silverling
      $nbSilverlings = $player['nb_silverlings'] + 1;
    }
    if ( in_array( 69, $plTiles ) ) { // knowledge tile 14: 2 more workers
      $nbWorkers += 2;
    }
    // If a die is selected, mark it as used, else an advantage was used so we reset it.
    $sqlDieOrAdv = ($dieNb === '0') ? "advantage=NULL, " : "die_".$dieNb."_used=1, ";
    $sqlSilverlings = isset($nbSilverlings) ? "nb_silverlings=".$nbSilverlings.", " : "";
    self::DbQuery( "UPDATE player SET has_moved_this_turn=1, ".
                      $sqlDieOrAdv.
                      $sqlSilverlings.
                      "nb_workers=$nbWorkers WHERE player_id=$plId" );
    $logIntro = self::getLogIntroDie( $adv, false );
    $logMessage = clienttranslate( '${logIntro} ${player_name} takes workers' ); // be more precise? (number, silverling?)
    $notifArgs = array(
                        'plId' => $plId,
                        'player_name' => $player['player_name'],
                        "logIntro" => ['log'=>$logIntro, 'args'=>[]],// args will be set a few lines below
                        'dieNb' => $dieNb,
                        'nbWorkers' => $nbWorkers,
                      );
    if ( isset($nbSilverlings) ) { $notifArgs["nbSilverlings"] = $nbSilverlings; } // for knowledge tile 13
    if ( $adv === null ) {
      $notifArgs["logIntro"]["args"]["dieImage"] = "die_".$dieValue."_".$player['player_color'];
    }
    self::logAndSendNotif( 'workersTaken', $notifArgs, $logMessage, $plId );
    $this->gamestate->nextState( "nextAction" );
  }

  function chooseDepot( $depot1, $depot2 ) {
    self::checkAction( 'chooseDepot' );
    // In this function:
    // 1st step: for each goods tile in selected depot(s), we check if there's already a space
    // in player's goods storage with goods of the same type. If there is one, we move this
    // goods tile in it and unset it so that it's not taken into account during the 2nd step
    // 2nd step: goods that don't already have goods of the same type in this player's
    // storage. If all goods in depot(s) can go to player's storage, move them now. Else,
    // go to chooseGoods state.
    $plId = self::getActivePlayerId();
    $this->sqlGoodsToMove = array();
    $this->sqlMarkedAsMoved = array();
    $this->notifGoodsToMove = array();
    $this->goodsImage = array();
    $this->zonesToRemove = array();
    $remainingTypes = array();
    if ( ! in_array( $depot1, array(1,2,3,4,5,6) ) ) {
      throw new BgaVisibleSystemException( "Wrong value for depot 1: $depot1" );
    }
    if ( $depot2 == -1 ) {
      $depots = "($depot1)";
    }
    else {
      if ( ! self::plHasTile( 60, $plId ) ) {
        throw new BgaVisibleSystemException( "Two depots given but player doesn't have knowledge tile 5" );
      }
      if ( ! in_array( $depot2, array(1,2,3,4,5,6) ) ) {
        throw new BgaVisibleSystemException( "Wrong value for depot 2: $depot2" );
      }
      if ( $depot1 == $depot2 ) {
        throw new BgaVisibleSystemException( "The two depots have the same value: $depot1 and $depot2" );
      }
      // Are these depots adjacent?
      if ( ( abs( $depot1 - $depot2 ) > 1 ) &&
            ( ! in_array($depot1, array(1,6)) || ! in_array($depot2, array(1,6)) ) ) {
        throw new BgaVisibleSystemException( "These two depots are not adjacent: $depot1 and $depot2" );
      }
      $depots = "($depot1,$depot2)" ;
    }
    $playerStorage = self::getPlayerGoodsStorage( $plId );
    $goodsInDepot = self::getCollectionFromDB( "SELECT * FROM goods ".
                    "WHERE location='main_depot' AND location_arg IN $depots" );
    foreach ( $goodsInDepot as $id => $goodsTile ) {
      $stSpace = array_search( $goodsTile['type'], $playerStorage );
      if ( $stSpace === false ) {
        // No goods of this type already in player's storage, so we don't move it now,
        // we only keep track of this goods' type (if not already done) for 2nd step
        if ( array_search( $goodsTile['type'], $remainingTypes ) === false ) {
          $remainingTypes[] = $goodsTile['type'];
        }
      }
      else {
        // Place this goods tile in the same space as goods of the same type
        $stSpace = self::getPart( $stSpace, 2 );
        self::moveGoodsToPlStorage( $goodsTile, $stSpace, $plId );
        // We now unset this tile so that it's not taken into account during the 2nd step.
        unset( $goodsInDepot[$id] );
      }
    }
    // 2nd step
    $nbRemTypes = count($remainingTypes);
    if ( count($playerStorage) == 3 || $nbRemTypes === 0 ) {
      // Do nothing in 2nd step because there's no space left in player's storage or
      // no goods to move
      $nextState = 'nextAction';
    }
    // If all remaining goods can go in free storage spaces, no choice is needed, add all
    // goods in player's storage, else go to chooseGoods state
    elseif ( $nbRemTypes <= (3 - count($playerStorage) ) ) {
      self::moveAllGoods( $goodsInDepot, $playerStorage, $remainingTypes, $plId );
      $nextState = 'nextAction';
    }
    else {
      // Store possible choices in DB
      self::setGameStateValue( 'depot1', $depot1 );
      if ( $depot2 != -1 ) {
        self::setGameStateValue( 'depot2', $depot2 );
      }
      $nextState = 'chooseGoods';
    }
    if ( $this->sqlGoodsToMove ) {
      self::dbAndNotifMoveGoods( $plId, $depots );
    }
    elseif ( $nextState == 'nextAction' ) {
      // No goods were moved and no goods can be chosen, so it means that this player chose an
      // empty depot or a depot in which no goods can be taken, so we notify about this.
      self::logAndSendNotif( 'noGoodsTaken',
                      array( "plId" => $plId, "player_name" => self::getActivePlayerName() ),
                      clienttranslate("\${player_name} doesn't take any goods: no goods can be taken in chosen depot(s)"),
                      $plId );
    }
    unset( $this->sqlGoodsToMove );
    unset( $this->sqlMarkedAsMoved );
    unset( $this->notifGoodsToMove );
    unset( $this->goodsImage );
    unset( $this->zonesToRemove );
    $this->gamestate->nextState( $nextState );
  }

  function chooseGoods( $nbListGoodsChosen ) {
    self::checkAction( 'chooseGoods' );
    $plId = self::getActivePlayerId();
    $this->sqlGoodsToMove = array();
    $this->sqlMarkedAsMoved = array();
    $this->notifGoodsToMove = array();
    $this->goodsImage = array();
    $this->zonesToRemove = array();
    $depot1 = self::getGameStateValue( 'depot1' );
    $depot2 = self::getGameStateValue( 'depot2' );
    $depots = ( $depot2 === '0' ) ? "($depot1)" : "($depot1,$depot2)";
    $playerStorage = self::getPlayerGoodsStorage( $plId );
    $nbFreeStorage = 3 - count( $playerStorage );
    $goodsChosen = explode( ',', $nbListGoodsChosen );
    $nbTypes = count( $goodsChosen );
    if ( $nbTypes !== $nbFreeStorage ) {
      throw new BgaVisibleSystemException( "chooseGoods(): wrong value supplied for goods type(s): $nbTypes type(s) instead of $nbFreeStorage" );
    }
    $goodsToMove = self::getCollectionFromDB( "SELECT id, type, location_arg, zone_nb ".
                    "FROM goods WHERE location='main_depot' ".
                    "AND location_arg IN $depots AND type IN ($nbListGoodsChosen)" );
    self::moveAllGoods( $goodsToMove, $playerStorage, $goodsChosen, $plId );
    self::dbAndNotifMoveGoods( $plId, $depots );
    self::setGameStateValue( 'depot1', 0 );
    self::setGameStateValue( 'depot2', 0 );
    unset( $this->sqlGoodsToMove );
    unset( $this->sqlMarkedAsMoved );
    unset( $this->notifGoodsToMove );
    unset( $this->goodsImage );
    unset( $this->zonesToRemove );
    $this->gamestate->nextState( "nextAction" );
  }

  function endAction() {
    self::checkAction( 'endAction' );
    $plId = self::getActivePlayerId();
    $playerName = self::getActivePlayerName();
    self::DbQuery( "UPDATE player SET advantage=NULL WHERE player_id=$plId");
    self::logAndSendNotif( 'advantageRefused',
                            array('player_name' =>  $playerName),
                            clienttranslate("\${player_name} doesn't use their advantage"),
                            $plId );
    $this->gamestate->nextState( "nextAction" );
  }

  function undoTurn() {
    self::checkAction( 'undoTurn' );
    self::processUndoTurn();
  }

  function processUndoTurn() {
    $plId = self::getActivePlayerId();
    $notifPiecesToMove = array();
    $piecesToMove = self::getObjectListFromDB( "SELECT * FROM moved_pieces" );
    $tilesBackup = self::getCollectionFromDB( "SELECT id, player_id, location, location_arg ".
                                            "FROM tiles_backup" );
    $goodsBackup = self::getCollectionFromDB( "SELECT * FROM goods_backup" );
    // For removeFromZone(), we need to get informations about the zone goods and discs are in
    $goodsOrig = self::getCollectionFromDB( "SELECT id, player_id, location, location_arg, ".
                                            "zone_nb FROM goods" );
    $oldShipPosition = self::getUniqueValueFromDB( "SELECT ship_position FROM player ".
                                    "WHERE player_id=$plId" );
    $minCanceledMoveId = self::getGameStateValue('first_move_to_cancel_id');
    $maxCanceledMoveId = self::getUniqueValueFromDB( "SELECT global_value FROM global ".
                                                    "WHERE global_id = 3" ) - 1;
    $movesToCancel = range( $minCanceledMoveId, $maxCanceledMoveId ); // Used to strike out message logs
    foreach ( $piecesToMove as $piece ) {
      // Fill $notifPiecesToMove with infos for notif
      if ( $piece['type'] === 'tile' ) {
        $notifPiecesToMove[] = array( 'type' => 'tile',
                                      'piece' => $tilesBackup[$piece['piece_id']] );
      }
      elseif ( $piece['type'] === 'bonusTile' ) {
        // No need to get backup table, the only possible move for a bonus tile is to go from main
        // board to player mini panel. So if a bonus tile has moved, we only need to know its id
        // to move it back to bonus_tiles_ctnr div.
        $notifPiecesToMove[] = array( 'type' => 'bonusTile',
                                      'piece' => array( 'id' => $piece['piece_id'] ) );
      }
      elseif ( $piece['type'] === 'goods' ) {
        $notifPiecesToMove[] = array( 'type' => 'goods',
                                      'piece' => $goodsBackup[$piece['piece_id']],
                                      'orig' => $goodsOrig[$piece['piece_id']] );
      }
    }
    // Reset number of sold goods and tooltip sold goods in the interface
    $nbSoldGoods = self::countSoldGoodsPerType( $goodsBackup, $plId );

    self::DbQuery( "DELETE FROM bonus_tiles" );
    self::DbQuery( "INSERT INTO bonus_tiles SELECT * FROM bonus_tiles_backup" );
    self::DbQuery( "DELETE FROM tiles" );
    self::DbQuery( "INSERT INTO tiles SELECT * FROM tiles_backup" );
    self::DbQuery( "DELETE FROM goods" );
    self::DbQuery( "INSERT INTO goods SELECT * FROM goods_backup" );
    self::DbQuery( "DELETE FROM depot_zones" );
    self::DbQuery( "INSERT INTO depot_zones SELECT * FROM depot_zones_backup" );
    self::DbQuery( "DELETE FROM moved_pieces" );
    self::DbQuery( "DELETE FROM temp_notifs" );
    self::setFirstMoveToCancelId();
    $playersBackup = self::getCollectionFromDB( "SELECT player_id, ship_order, gds_stor_0, gds_stor_1, ".
                                    "gds_stor_2, nb_workers, nb_silverlings, ship_position, ".
                                    "ship_level, hasKnowledge27, player_score, player_score_aux ".
                                    "FROM player_backup" );
    foreach ( $playersBackup as $id => $pl ) {
      if ( $plId == $id ) {
        $newTurnOrder = $pl['ship_order'];// To move player name in disc order list in UI
        // NULL must be changed to "NULL"
        foreach ( array('0','1','2') as $i ) {
          if ( $pl['gds_stor_'.$i] === null ) {
            $pl['gds_stor_'.$i] = 'NULL';
          }
        }
        $this->bga->playerScore->set($id, $pl['player_score'], null);
        $this->bga->playerScoreAux->set($id, $pl['player_score_aux'], null);
        self::DbQuery( "UPDATE player SET ship_order=".$pl['ship_order'].", has_moved_this_turn=0,".
              " gds_stor_0=".$pl['gds_stor_0'].", gds_stor_1=".$pl['gds_stor_1'].
              ", gds_stor_2=".$pl['gds_stor_2'].", nb_workers=".$pl['nb_workers'].
              ", nb_silverlings=".$pl['nb_silverlings'].", ship_position=".$pl['ship_position'].
              ", ship_level=".$pl['ship_level'].", die_1_used=0, die_2_used=0, ".
              "die_chosen=NULL, tile_in_storage_chosen=NULL, tile_bought=0, dont_buy=0, ". // Warning! tile_bought = 0 only for active player. If we ever UPDATE tile_bought of other players, we must get it in $playersBackup
              "advantage=NULL, hasKnowledge27=".$pl['hasKnowledge27']." WHERE player_id=$id" );
      }
      else {
        self::DbQuery( "UPDATE player SET ship_order=".$pl['ship_order'].
                        ", ship_level=".$pl['ship_level']." WHERE player_id=$id" );
      }
    }
    self::setGameStateValue( 'depot1', 0 );
    self::setGameStateValue( 'depot2', 0 );

    $plUpd = $playersBackup[$plId];
    if ( self::getGameStateValue('seeOnlyConfirmedMoves') == 2 ) {
      self::DbQuery( "UPDATE gamelog SET cob_canceled=1 ".
                      "WHERE gamelog_move_id IN (".implode(',', $movesToCancel).")" );
    }
    $notifArgs = [
                  'plId' => $plId,
                  'player_name' => self::getActivePlayerName(),
                  'piecesToMove' => $notifPiecesToMove,
                  'nbWorkers' => $plUpd['nb_workers'],
                  'nbSilverlings' => $plUpd['nb_silverlings'],
                  'nbSoldGoods' => $nbSoldGoods,
                  'plScore' => $plUpd['player_score'],
                  // ship position and level (level of other players given by server, or incremented by client if same pos and level>=$plUpd['ship_level']?)
                  'shipPosition' => $plUpd['ship_position'],
                  'shipLevel' => $plUpd['ship_level'],
                  'oldShipPosition' => $oldShipPosition,
                  'movesToCancel' => $movesToCancel,
                  'newTurnOrder' => $newTurnOrder,
    ];
    if ( self::getGameStateValue('seeOnlyConfirmedMoves') != 2 ) {
      self::notifyPlayer( $plId, "undoTurn",
                clienttranslate( 'All actions from the beginning of your turn are cancelled' ),
                $notifArgs);
    }
    else {
      self::notifyAllPlayers( "undoTurn",
                clienttranslate( "All actions from the beginning of \${player_name}'s turn are cancelled" ),
                $notifArgs);
    }
    $this->gamestate->nextState( "undoTurn" );
  }

  function turnConfirmed() {
    self::checkAction( 'turnConfirmed' );
    $actPlId = self::getActivePlayerId();
    $notifs = self::getObjectListFromDB( "SELECT * FROM temp_notifs" );
    foreach ( $notifs as $notif ) {
      $notifArgs = json_decode( $notif['notif_args'], true );

      // Stats only when turn confirmed so that undone actions are not counted
      self::updateStatsEndOfTurn( $notif['notif_type'], $notifArgs );

      if ( self::getGameStateValue('seeOnlyConfirmedMoves') != 2 ) {
        // Send this notification to all players, but in JS it will be ignored for the active
        // player, because they already received this notification during their turn.
        $notifArgs['plToIgnore'] = $actPlId;
        $notifArgs['preserveArgsInHistory'] = ['plToIgnore'];
        self::notifyAllPlayers( $notif['notif_type'], $notif['message'], $notifArgs );
      }
    }
    $this->gamestate->nextState( "nextTurn" );
  }


//////////////////////////////////////////////////////////////////////////////
//////////// Game state arguments
////////////

    /*
        Here, you can create methods defined as "game state arguments" (see "args" property in states.inc.php).
        These methods function is to return some additional information that is specific to the current
        game state.
    */

  function argPlayerAction() {
    $plId = self::getActivePlayerId();
    $player = self::getObjectFromDB( "SELECT player_id, board_nb, gds_stor_0, gds_stor_1, gds_stor_2, ".
                                    "nb_workers, die_1, die_2, die_1_used, die_2_used ".
                                    "FROM player WHERE player_id=$plId" );
    $playerTiles = self::getCollectionFromDB( "SELECT * FROM tiles WHERE player_id=$plId ".
                                              "AND location='estate'" );
    $tilesInStorage = self::getCollectionFromDB( "SELECT * FROM tiles ".
                                    "WHERE player_id=$plId AND location='storage'" );
    $availableDice = [];
    if ( $player['die_1_used'] === '0' ) {
      $availableDice[1] = ['placeTile'=>[],'sellGoods'=>[],'takeTile'=>['tiles'=>[],'depots'=>[]]];
    }
    if ( $player['die_2_used'] === '0' ) {
      $availableDice[2] = ['placeTile'=>[],'sellGoods'=>[],'takeTile'=>['tiles'=>[],'depots'=>[]]];
    }
    $this->possibleMoves = $availableDice;
    foreach ( $availableDice as $dieNb => $possMovesForDie ) {
      foreach ( $tilesInStorage as $tileToTest ) {
        self::updatePossiblePlaceMoves( $player, $dieNb, null, $playerTiles, $tileToTest );
      }
      self::updatePossibleSellMoves( $player, $dieNb, null, $playerTiles );
      self::updatePossibleTakeMoves( $player, $dieNb, null, $playerTiles );
    }
    unset($this->occupiedSpaces);
    unset($this->plBuildings);
    return [ 'discardPossible' => (count( $tilesInStorage ) == 3 ) ? true : false, // Exp. shields: false also if player has shield 4
            'possibleMoves' => $this->possibleMoves,
          ];
  }

  function argAdvPlaceTile() {
    // Get tiles that can be placed without die with the city hall advantage
    $plId = self::getActivePlayerId();
    $player = self::getObjectFromDB( "SELECT player_id, board_nb FROM player WHERE player_id=$plId" );
    $playerTiles = self::getCollectionFromDB( "SELECT * FROM tiles WHERE player_id=$plId ".
                                              "AND location='estate'" );
    $tilesInStorage = self::getCollectionFromDB( "SELECT * FROM tiles ".
                                    "WHERE player_id=$plId AND location='storage'" );
    $this->possibleMoves = [ 0 => [ 'placeTile'=>[] ] ];
    foreach ( $tilesInStorage as $tileToTest ) {
      self::updatePossiblePlaceMoves( $player, 0, 'cityhall', $playerTiles, $tileToTest );
    }
    unset($this->occupiedSpaces);
    unset($this->plBuildings);
    return array( 'possibleMoves' => $this->possibleMoves );
  }

  function argCastleAdvAction() {
    // Get tiles that can be placed without die with the castle advantage
    $plId = self::getActivePlayerId();
    $player = self::getObjectFromDB( "SELECT player_id, board_nb, gds_stor_0, gds_stor_1, ".
                                    "gds_stor_2 FROM player WHERE player_id=$plId" );
    $playerTiles = self::getCollectionFromDB( "SELECT * FROM tiles WHERE player_id=$plId ".
                                              "AND location='estate'" );
    $tilesInStorage = self::getCollectionFromDB( "SELECT * FROM tiles ".
                                    "WHERE player_id=$plId AND location='storage'" );
    $this->possibleMoves = [ 0 => [ 'takeTile'=>['tiles'=>[]], 'placeTile'=>[], 'sellGoods'=>[] ] ];
    foreach ( $tilesInStorage as $tileToTest ) {
      self::updatePossiblePlaceMoves( $player, 0, 'castle', $playerTiles, $tileToTest );
    }
    self::updatePossibleSellMoves( $player, 0, null, $playerTiles );
    self::updatePossibleTakeMoves( $player, 0, null, $playerTiles );
    unset($this->occupiedSpaces);
    unset($this->plBuildings);
    return array( 'possibleMoves' => $this->possibleMoves );
  }

  function argAdvTakeTile() {
    $plId = self::getActivePlayerId();
    $advantage = self::getUniqueValueFromDB( "SELECT advantage FROM player WHERE player_id=$plId" );
    $advantageMap = [ 'carpenter' => "('building')",
                      'church' => "('mine','knowledge','castle')",
                      'market' => "('ship','animal')", ];
    $types = $advantageMap[$advantage];
    $possibleTiles = self::getObjectListFromDB( "SELECT id FROM tiles WHERE location='mainboard' AND location_arg<24 AND type IN $types", true );
    return array( 'possibleTiles' => $possibleTiles );
  }

  function argConfirmTurn() {
    $plId = self::getActivePlayerId();
    $discardPossible = false;
    $bBuyWithWorkers = false;
    $nbInStorage = self::getUniqueValueFromDB( "SELECT COUNT(id) FROM tiles WHERE player_id=$plId AND location='storage'" );
    if ( $nbInStorage == 3 ) {
      $editionOption = self::getGameStateValue( "editionOption" );
      if ( $editionOption == 2 && self::plHasTile( '61', $plId ) ) {
        $bBuyWithWorkers = true;
      }
      $player = self::getNonEmptyObjectFromDB( "SELECT tile_bought, nb_silverlings, nb_workers FROM player WHERE player_id=$plId" );
      if ( $player['tile_bought'] == 0 && ( $player['nb_silverlings'] > 1 || $bBuyWithWorkers && $player['nb_workers'] > 1 ) ) {
        $discardPossible = true;
      }
    }
    return array( 'discardPossible' => $discardPossible );
  }

  function argChooseDepot() {
    $plId = self::getActivePlayerId();
    return array( 'hasKnowledge5' => self::plHasTile( "60", $plId ) );
  }

  function argChooseGoods() {
    $plId = self::getActivePlayerId();
    $playerStorage = self::getPlayerGoodsStorage( $plId );
    $nbToSelect = 3 - count( $playerStorage );
    if ( $nbToSelect < 1 ) {
      throw new BgaVisibleSystemException( "No free goods storage found in chooseGoods gamestate" );
    }
    $depot1 = self::getGameStateValue( 'depot1' );
    $depot2 = self::getGameStateValue( 'depot2' );
    $depots = ( $depot2 === '0' ) ? "($depot1)" : "($depot1,$depot2)";
    $goodsInDepot = self::getCollectionFromDB( "SELECT * FROM goods ".
                    "WHERE location='main_depot' AND location_arg IN $depots" );
    // Check how many goods there are from each present type in this(these) depot(s) (array_column present?)
    $goodsToChooseAmong = array();
    foreach ( $goodsInDepot as $goodsTile ) {
      $type = $goodsTile['type'];
      if ( ! isset( $goodsToChooseAmong[$type] ) ) {
        $goodsToChooseAmong[$type] = 1;
      }
      else {
        $goodsToChooseAmong[$type]++;
      }
    }
    return array( 'goodsToChooseAmong' => $goodsToChooseAmong, 'nbToSelect' => $nbToSelect );
  }

//////////////////////////////////////////////////////////////////////////////
//////////// Game state actions
////////////

    /*
        Here, you can create methods defined as "game state actions" (see "action" property in states.inc.php).
        The action method of state X is called everytime the current game state is set to X.
    */

  function stSetupVariant() {
    $players = self::getObjectListFromDB( "SELECT player_id FROM player",true );
    $setupOption = self::getGameStateValue('setupOption');
    $editionOption = self::getGameStateValue('editionOption');
    $bNoCastleChoice = self::isBeginnerSetup();

    if ( $setupOption == 1 ) {
      // 2 board nbs for each player
      $twoSidedBoards = $this->twoSidedBoards[$editionOption];
      shuffle( $twoSidedBoards );
      foreach ( $players as $plId ) {
        [ $avBoardNb1, $avBoardNb2 ] = array_pop( $twoSidedBoards );
        self::DbQuery( "UPDATE player SET board_choice_1='".$avBoardNb1."', board_choice_2='".
                        $avBoardNb2."' WHERE player_id=".$plId );
        // Currently this notif will never reach clients because it happens before any player
        // action (their game page isn't loaded yet), but it's safer to have it anyway in case
        // we ever implement something that happens before board choice.
        $avBoards = [ [ 'boardNb' => $avBoardNb1, 'estSp' => $this->estateSpaces[$avBoardNb1] ],
                      [ 'boardNb' => $avBoardNb2, 'estSp' => $this->estateSpaces[$avBoardNb2] ] ];
        self::notifyPlayer( $plId, 'availableBoards', '', [ 'avBoards' => $avBoards ] );
      }
      $this->gamestate->nextState( "setupChoices" );
      return;
    }

    if ( $setupOption == 6 ) {// beginner board 1
      $boardNb = '1';
    }
    elseif ( $setupOption == 7 ) {// beginner board 2
      $boardNb = '2';
    }
    elseif ( $setupOption == 2 ) {// beginner board 1 or 2
      $boardNb = bga_rand(1,2);
    }
    elseif ( $setupOption == 5 ) {// identical random board
      $boardNb = array_rand( $this->estateSpaces ); // Must be changed if more boards from expansions are added
    }
    elseif ( $setupOption == 4 ) {// without board 8 (unbalanced)
      unset( $this->estateSpaces['8'] );
    }

    foreach ( $players as $plId ) {
      $plBoardNb = isset($boardNb) ? $boardNb : array_rand( $this->estateSpaces );
      self::DbQuery( "UPDATE player SET board_nb='$plBoardNb' WHERE player_id=".$plId );
      if ( ! $bNoCastleChoice ) { // only if not a beginner setup, because in case of a beginner
                      // setup, pl estSpaces will be sent for all players at the same time with castles
        self::notifyPlayer( $plId, 'playerEstate', '', [
                                                'plId' => $plId,
                                                'plEstSpaces' => $this->estateSpaces[$plBoardNb],
                                                'board_nb' => $plBoardNb,
                                                ] );
      }
    }
    if ( $bNoCastleChoice ) {
      // Place starting castle
      $castles = self::getObjectListFromDB( "SELECT id, sprite_pos FROM tiles ".
                      "WHERE location_arg='castle' LIMIT ".count($players) );
      $sqlImplode = [];
      $tilesToPlace = [];
      foreach ( $players as $plId ) {
        $castle = array_shift( $castles );
        $sqlImplode[] = "(".$castle['id'].",'castle','castle',".
                        $castle['sprite_pos'].",'estate',18,".$plId.")";
        $tilesToPlace[] = array( "id" => $castle['id'],
                                "sprite_pos" => $castle['sprite_pos'],
                                "location" => "estate",
                                "location_arg" => 18,
                                "player_id" => $plId,
                              );
      }
      self::DbQuery( "REPLACE INTO tiles VALUES ".implode( ',', $sqlImplode ) );
      // No notif now, will be notified in stNewPhase
      $this->gamestate->nextState( "noChoice" );
    }
    else {
      $this->gamestate->nextState( "setupChoices" );
    }
  }

  function stSetupChoices() {
    $this->gamestate->setAllPlayersMultiactive();
  }

  function stNewPhase() {
    $drawnTiles = array();
    $nbPlayers = self::getPlayersNumber();
    $phaseNb = self::incGameStateValue( 'phase', 1 );

    if ( $phaseNb == 1 ) {
      // Notify all players about player boards and starting castles
      self::DbQuery( "UPDATE player SET board_choice_1=NULL, board_choice_2=NULL" ); // Not sure it's really important
      $boardNbs = self::getCollectionFromDB( "SELECT player_id, board_nb FROM player", true );
      $allPlEstSpaces = array_map( function($bdNb){ return $this->estateSpaces[$bdNb]; }, $boardNbs );
      $castles = self::getCollectionFromDB( "SELECT id, sprite_pos, location, location_arg, player_id ".
                                      "FROM tiles WHERE location='estate'" );
      self::notifyAllPlayers( 'startingBoardsAndCastles', '', [
                                                        'allPlEstSpaces' => $allPlEstSpaces,
                                                        'boardNbs' => $boardNbs,
                                                        'castles' => $castles,
                                                        'beginnerSetup' => self::isBeginnerSetup(),
                                                      ] );
    }
    else {
      // Remove remaining tiles from the main board
      self::DbQuery( "UPDATE tiles SET location='discard', location_arg=".($phaseNb-1).
                      " WHERE location='mainboard'" );
    }

    // Draw new tiles for the main board
    $sql = "SELECT location_arg, id, type, ".
                    "subtype, sprite_pos, location FROM tiles WHERE location='draw'";
    // Cloister expansion: if ( getGameStateValue('cloister') == 1 ) $sql .= " AND location_arg != 'cloister'";
    $availableTiles = self::getDoubleKeyCollectionFromDB( $sql );
    foreach ( $availableTiles as $type => $tiles ) {
      // Type is 'castle', 'ship', etc., or 'black' for the central depot.
      // Spaces on the main board where these drawn tiles will be placed:
      $drawData = $this->tilesDrawnPerType[$type][$nbPlayers];
      if ( $nbPlayers == 3 && ( $type == 'mine' || $type == 'castle' ) ) {
        $drawData = ( in_array( $phaseNb, array(2,4) ) ) ? $drawData['even'] : $drawData['odd'];
      }
      // Cloister expansion: if ( $type == "black" ) array_shift( $drawData );
      // Randomly draw the expected number of tiles
      $nbOfTiles = count( $drawData );
      shuffle( $tiles );
      $tilesToAdd = array_slice( $tiles, 0, $nbOfTiles );
      // On which spaces on the main board will these tiles be placed? (set
      // location_arg to depot spaceId according to type)
      for ( $i=0;$i<$nbOfTiles;$i++ ) {
        $tilesToAdd[$i]['location_arg'] = $drawData[$i];
        $tilesToAdd[$i]['location'] = "mainboard";
      }
      $drawnTiles = array_merge( $drawnTiles, $tilesToAdd );
    }
    $sqlImplode = array();
    foreach ( $drawnTiles as $tile ) {
      $sqlImplode[] = "(".$tile['id'].",'".$tile['type']."','".$tile['subtype']."',".
                      $tile['sprite_pos'].",'mainboard',".$tile['location_arg'].",NULL)";
    }
    self::DbQuery( "REPLACE INTO tiles VALUES ". implode( ',', $sqlImplode ) );

    // place 5 goods in their face-up space
    $availableGoods = self::getCollectionFromDB( "SELECT * FROM goods WHERE location='draw'" );
    shuffle( $availableGoods );
    $drawnGoods = array();
    $sqlImplode = array();
    for ( $i=0;$i<5;$i++ ) {
      $drawnGoods[$i] = $goods = $availableGoods[$i];
      $sqlImplode[] = "(".$goods['id'].",".$goods['type'].",'main_round',".($i+1).",NULL,NULL)";
      $drawnGoods[$i]['location_arg'] = $i+1;
      $drawnGoods[$i]['location'] = 'main_round';
    }
    self::DbQuery( "REPLACE INTO goods VALUES ". implode( ',', $sqlImplode ) );

    self::notifyAllPlayers( "newPhase",
                            clienttranslate( 'New phase (${phaseLetter}): new tiles and new goods are drawn' ),
                            array(
                                'phaseLetter' => chr( 64 + $phaseNb ), // phase A, B, ... instead of 1, 2, ...
                                'phaseNb' => $phaseNb,
                                'drawnTiles' => $drawnTiles,
                                'drawnGoods' => $drawnGoods,
                            ) );

    $this->gamestate->nextState();
  }

  function stNewRound() {
    $prevRoundNb = self::getGameStateValue( "round" );
    $roundNb = ( $prevRoundNb == 5 ) ? 1 : $prevRoundNb+1;
    self::setGameStateValue( "round", $roundNb );
    $players = self::getCollectionFromDB( "SELECT player_id, player_name, ship_order, ship_position, ".
                                          "ship_level, nb_dice_rolled, nb_double_rolled FROM player" );
    $dice = array();

    // Place next good in a random depot
    $goodsTile = self::getObjectFromDB( "SELECT id, type FROM goods ".
                    "WHERE location='main_round' AND location_arg=$roundNb" );
    $depot = bga_rand(1,6);
    self::setGameStateValue( 'white_die', $depot );
    // In main board goods depots, Zones are used to display different goods type in
    // different stacks. So we need to know in which zone we must place this new goods tile.
    $zonesInDepot = self::getCollectionFromDB( "SELECT zone_nb, goods_type FROM depot_zones ".
                                    "WHERE depot=$depot", true );
    if ( count($zonesInDepot) === 0 ) {
      // There is no goods (nor shield) in this depot, so we place this new goods tile in
      // a new zone (zone 0)
      $newZone = $zoneNb = 0;
    }
    else {
      // Is there already a zone with this goods tile type (number)?
      $zoneNb = array_search( $goodsTile['type'], $zonesInDepot );
      if ( $zoneNb === false ) {
        // There's no zone with this goods type, so we look for the first free zone
        $i=0;
        do {
          if ($i>5) {
            throw new BgaVisibleSystemException( "BUG: no zone with this type nor free zone found." );
          }
          // Is there a zone nb $i?
          if ( ! isset( $zonesInDepot[$i] ) ) {
            // No tile in this zone, so we create a new zone and place the new goods tile in it
            $newZone = $zoneNb = $i;
          }
          $i++;
        } while ( $zoneNb === false );
      }
    }

    self::DbQuery( "UPDATE goods SET location='main_depot', location_arg=$depot, ".
                    "zone_nb=$zoneNb WHERE id=".$goodsTile['id'] );
    if ( isset($newZone) ) {
      self::DbQuery( "INSERT INTO depot_zones VALUES ($depot,$newZone,".$goodsTile['type'].")" );
    }

    // Set turn order (according to ship order) and dice values for this round
    foreach ( $players as $plId => $player ) {
      if ( $player['ship_order'] == 1 ) {
        $nextPlayer = $plId;
      }
      $die1 = bga_rand(1,6);
      $die2 = bga_rand(1,6);
      // Double statistics
      $nbDouble = ( $die1 === $die2 ) ? $player['nb_double_rolled']+1 : $player['nb_double_rolled'];
      $nbRolled = $player['nb_dice_rolled']+1;
      self::setStat( $nbDouble*100/$nbRolled, 'double_percentage', $plId );
      self::DbQuery( "UPDATE player SET turn_order=".$player['ship_order'].", has_moved_this_turn=0, ".
                      "die_1=$die1, die_2=$die2, die_1_used=0, die_2_used=0, tile_bought=0, dont_buy=0, ".
                      "nb_dice_rolled=$nbRolled, nb_double_rolled=$nbDouble WHERE player_id=$plId" );
      $dice[] = array( "plId" => $plId, "dieNb" => 1, "dieValue" => $die1 );
      $dice[] = array( "plId" => $plId, "dieNb" => 2, "dieValue" => $die2 );
    }
    self::fillTempTables();

    self::notifyAllPlayers( "newRound",
                            clienttranslate('New round (round ${roundNb}): dice are rolled, white die is ${depot}'),
                            array(
                                'roundNb' => $roundNb,
                                'depot' => $depot,
                                'zoneNb' => $zoneNb,
                                'goodsId' => $goodsTile['id'],
                                'dice' => $dice,
                            ) );
    // Activate next player
    self::newTurn( $nextPlayer, $players[$nextPlayer]['player_name'] );
    $this->gamestate->nextState();
  }

  function stNextAction() {
    $plId = self::getActivePlayerId();
    $player = self::getObjectFromDB( "SELECT die_1_used, die_2_used FROM player WHERE player_id=$plId" );
    if ( $player['die_1_used'] === "0" || $player['die_2_used'] === "0" ) {
      // Next action for the same player
      $this->gamestate->nextState( 'nextAction' );
    }
    else {
      // Go to confirmTurn state
      $this->gamestate->nextState( 'askConfirmTurn' );
    }
  }

  function stNextTurn() {
    $actPlId = self::getActivePlayerId();
    $players = self::getNonEmptyCollectionFromDB( "SELECT player_id, player_name, turn_order, ".
                                  "nb_silverlings, nb_workers FROM player" );
    $actPlayer = $players[$actPlId];
    $phase = self::getGameStateValue( 'phase' );
    $editionOption = self::getGameStateValue( "editionOption" );
    self::emptyTempTables();
    self::notifyAllPlayers( 'turnPlayed', '', array('plId'=>$actPlId) );
    if ( $actPlayer['turn_order'] == count($players) ) {
      // All players have played this round
      if ( self::getGameStateValue( 'round' ) == 5 ) {
        // End of phase
        // Silverlings for mines (+ worker if knowledge tile 2)
        $nbSilverlings = array_column( $players, 'nb_silverlings', 'player_id' );
        $nbWorkers = array_column( $players, 'nb_workers', 'player_id' );
        $tiles = self::getCollectionFromDB( "SELECT id, player_id, type FROM tiles ".
                                        "WHERE location='estate' AND (type='mine' OR id=57)" );
        $plHasKn2 = isset( $tiles[57] ) ? $tiles[57]['player_id'] : null;
        foreach ($tiles as $tile ) {
          if ( $tile['type'] == 'mine' ) {
            $nbSilverlings[$tile['player_id']]++;
            if ( $tile['player_id'] == $plHasKn2 ) {
              $nbWorkers[$tile['player_id']]++;
            }
          }
        }
        foreach ( $players as $plId => $player ) {
          self::DbQuery( "UPDATE player SET nb_silverlings=".$nbSilverlings[$plId].", nb_workers=".
                          $nbWorkers[$plId]." WHERE player_id=$plId" );
        }
        $logMessage = clienttranslate( 'End of phase: mines produce silver coins' );
        self::notifyAllPlayers( 'endOfPhase', $logMessage,
                            array(
                                'nbSilverlings' => $nbSilverlings,
                                'nbWorkers' => $nbWorkers,
                            ) );
        if ( $phase >= 5 ) {
          $this->gamestate->nextState( 'finalScoring' );
        }
        else {
          $this->gamestate->nextState( 'nextPhase' );
        }
      }
      else {
        $this->gamestate->nextState( 'nextRound' );
      }
    }
    else {
      // Next player turn
      foreach ( $players as $player ) {
        if ( $player['turn_order'] == $actPlayer['turn_order'] + 1 ) {
          $nextPlayer = $player['player_id'];
          $playerName = $player['player_name'];
          continue;
        }
      }
      self::fillTempTables();
      self::newTurn( $nextPlayer, $playerName );
      $this->gamestate->nextState( 'nextAction' );
    }
  }

  function stFinalScoring() {
    $players = self::getNonEmptyCollectionFromDB( "SELECT player_id, player_name, player_color, player_score,".
                                    " nb_workers, nb_silverlings, ship_position, ship_level FROM player" );
    $allPlayersTiles = self::getDoubleKeyCollectionFromDB( "SELECT player_id, id, subtype, type, sprite_pos FROM tiles WHERE location='estate'" );
    $allPlayersSoldGoods = self::getDoubleKeyCollectionFromDB( "SELECT player_id, id, type FROM goods WHERE location='sold'", true );
    $allPlayersUnsoldGoods = self::getDoubleKeyCollectionFromDB( "SELECT player_id, id, type FROM goods WHERE location='storage'", true );
    $allPlayersBonusTiles = self::getCollectionFromDB( "SELECT id, location AS player_id FROM bonus_tiles WHERE location IS NOT NULL", true );
    $editionOption = self::getGameStateValue('editionOption');
    $scoreTable = self::initScoreTable();
    $plTotalScores = [];
    foreach ( $players as $plId => $player ) {
      $playerTiles = array_key_exists( $plId, $allPlayersTiles ) ? $allPlayersTiles[$plId] : [];
      $plColor = $player['player_color'];
      $plName = $player['player_name'];
      $column = count($playerTiles)!==0 ? array_column( $playerTiles, 'subtype' ) : [];
      $count = array_count_values( $column );
      $plTotal = 0;
      $scoreTable['header'][$plId] = $plName;
      $plTotal += $scoreTable['inGame'][$plId] = $player['player_score'];

      // Yellow Tiles:
      $yTScore = 0;
      foreach ( $this->scoringWithBuildingsTiles as $tileId => $subtype ) {
        if ( array_key_exists( $tileId, $playerTiles ) && array_key_exists( $subtype, $count ) ) {
          $yTScore += $buildingScore = $count[$subtype] * 4;
          self::notifyAllPlayers( 'tileScoring',
                                  clienttranslate('${tileImage}: ${player_name} scores ${plScore} points (${nb} * ${subtype})'),
                                  ['i18n' => ['subtype'],
                                    'plId' => $plId,
                                    'player_name' => $plName,
                                    'id' => $tileId,
                                    'plColor' => $plColor,
                                    'plScore' => $buildingScore,
                                    'tileImage' => self::getTileImage( $playerTiles[$tileId] ),
                                    'nb' => $count[$subtype],
                                    'subtype' => $this->cltTrsl[$subtype],
                                  ] );
        }
      }
      // #15:
      if ( array_key_exists( 70, $playerTiles ) && array_key_exists( $plId, $allPlayersSoldGoods ) ) {
        $mult = $editionOption == '1' ? 3 : 2;
        $nbSGTypes = count( array_unique( $allPlayersSoldGoods[$plId] ) );
        $yTScore += $sc70 = $mult * $nbSGTypes;
        self::notifyAllPlayers( 'tileScoring',
                                clienttranslate('${tileImage}: ${player_name} scores ${plScore} points (${nb} different type(s) of goods)'),
                                ['plId' => $plId,
                                  'player_name' => $plName,
                                  'id' => 70,
                                  'plColor' => $plColor,
                                  'plScore' => $sc70,
                                  'tileImage' => self::getTileImage( $playerTiles[70] ),
                                  'nb' => $nbSGTypes,
                                ] );
      }
      // #24:
      if ( array_key_exists( 79, $playerTiles ) ) {
        $nbAnTypes = 0;
        foreach ( ['chicken','cow','pig','sheep'] as $type ) { // Expansion: add 'geese'
          if ( in_array( $type, $column ) ) {
            $nbAnTypes ++;
          }
        }
        $yTScore += $sc79 = $nbAnTypes * 4;
        self::notifyAllPlayers( 'tileScoring',
                                clienttranslate('${tileImage}: ${player_name} scores ${plScore} points (${nb} different type(s) of animals)'),
                                ['plId' => $plId,
                                  'player_name' => $plName,
                                  'id'=>79,
                                  'plColor'=>$plColor,
                                  'plScore'=>$sc79,
                                  'tileImage' => self::getTileImage( $playerTiles[79] ),
                                  'nb' => $nbAnTypes,
                                ] );
      }
      // #25:
      if ( array_key_exists( 80, $playerTiles ) && array_key_exists( $plId, $allPlayersSoldGoods ) ) {
        $yTScore += $sc80 = count( $allPlayersSoldGoods[$plId] );
        self::notifyAllPlayers( 'tileScoring',
                                clienttranslate('${tileImage}: ${player_name} scores ${plScore} points (${plScore} sold goods)'),
                                ['plId' => $plId,
                                  'player_name' => $plName,
                                  'id'=>80,
                                  'plColor'=>$plColor,
                                  'plScore'=>$sc80,
                                  'tileImage' => self::getTileImage( $playerTiles[80] ),
                                ] );
      }
      // #26:
      if ( array_key_exists( 81, $playerTiles ) ) {
        $mult = $editionOption == '1' ? 2 : 3;
        $nbBonTiles = in_array( $plId, $allPlayersBonusTiles ) ? array_count_values( $allPlayersBonusTiles )[$plId] : 0;
        $yTScore += $sc81 = $mult * $nbBonTiles;
        self::notifyAllPlayers( 'tileScoring',
                                clienttranslate('${tileImage}: ${player_name} scores ${plScore} points (${nb} bonus tile(s))'),
                                ['plId' => $plId,
                                  'player_name' => $plName,
                                  'id'=>81,
                                  'plColor'=>$plColor,
                                  'plScore'=>$sc81,
                                  'tileImage' => self::getTileImage( $playerTiles[81] ),
                                  'nb' => $nbBonTiles,
                                ] );
      }
      $plTotal += $scoreTable['yellowTiles'][$plId] = $yTScore;

      // Other points:
      $plTotal += $scoreTable['unsoldGoods'][$plId] = $unsGdsScore = array_key_exists( $plId, $allPlayersUnsoldGoods ) ?
              count( $allPlayersUnsoldGoods[$plId] )
              : 0;
      $plTotal += $scoreTable['silverlings'][$plId] = $sScore = $player['nb_silverlings'];
      $plTotal += $scoreTable['workers'][$plId] = $wScore = (int)floor($player['nb_workers']/2);

      self::setStat( $yTScore, 'points_knowledgeTiles', $plId );
      self::setStat( $unsGdsScore, 'points_unsGoods', $plId );
      self::setStat( $sScore, 'points_silverlings', $plId );
      self::setStat( $wScore, 'points_workers', $plId );
      self::setStat( $plTotal, 'points_total', $plId );
      self::notifyAllPlayers( 'remScoring',
                              clienttranslate('${player_name} scores ${unsGdsScore} point(s) for unsold goods, ${sScore} point(s) for remaining silver coins, and ${wScore} point(s) for remaining workers'),
                              ['plId' => $plId,
                                'player_name' => $plName,
                                'unsGdsScore' => $unsGdsScore,
                                'sScore' => $sScore,
                                'wScore' => $wScore,
                              ]);

      // Total:
      $scoreTable['total'][$plId] = $plTotalScores[$plId] = $plTotal;
      // Tie breaker:
      $scoreTable['freespaces'][$plId] = 37 - count( $playerTiles );
    }
    foreach ( $players as $plId => $player ) {
      $inGame = $scoreTable['inGame'][$plId];
      $freeSpaces = $scoreTable['freespaces'][$plId];
      $discPos = $player['ship_position'];
      $discLevel = $player['ship_level'];
      $tieBreaker = $freeSpaces * 100 + (6-$discPos) * 10 + (4-$discLevel);
      $this->bga->playerScore->set($plId, $plTotalScores[$plId], null);
      $this->bga->playerScoreAux->set($plId, $tieBreaker, null);
      self::DbQuery( "UPDATE player SET score_ingame=$inGame, freespaces=$freeSpaces WHERE player_id=$plId" );
    }
    // Should we display a message in the log if two players have the same score, detailing the tie breaker(s)? Maybe not detailing the number, only giving the rule.
    $nbDiffScores = array_unique( $plTotalScores );
    if ( count ( $nbDiffScores ) < count( $players ) ) {
      arsort( $nbDiffScores ); // Highest scores first
      foreach ( $nbDiffScores as $score ) {
        $plHavingThisScore = array_keys( $plTotalScores, $score );
        if ( count( $plHavingThisScore ) > 1 ) {
          // Several players have this score
          $plNames = [];
          foreach ( $plHavingThisScore as $id ) {
            $plNames[] = $players[$id]['player_name'];
          }
          $playerList = implode( ', ', $plNames );
          self::notifyAllPlayers( 'message',
                          clienttranslate('Some players (${playerList}) are tied (${score} points), tie breaker rule applies (most empty spaces, then last in turn order)'),
                          [ 'playerList' => $playerList, 'score' => $score ] );
        }
      }
    }
    else {
      // Remove freespaces line from scoring table if nobody is tied
      unset( $scoreTable['freespaces'] );
    }
    self::notifyAllPlayers( 'finalScoring', '', [ 'scoreTable'=> $scoreTable ]);
    $this->gamestate->nextState();
  }

//////////////////////////////////////////////////////////////////////////////
//////////// Zombie
////////////

    /*
        zombieTurn:

        This method is called each time it is the turn of a player who has quit the game (= "zombie" player).
        You can do whatever you want in order to make sure the turn of this player ends appropriately
        (ex: pass).
    */

  function zombieTurn( $state, $plId ) {
    $statename = $state['name'];

      if ($state['type'] === "activeplayer") {
        $hasMovedThisTurn = self::getUniqueValueFromDB( "SELECT has_moved_this_turn FROM player WHERE player_id=$plId" );
        if ( $statename == 'playerAction' && ! $hasMovedThisTurn ) {
          $this->gamestate->nextState( "zombiePass" );
        }
        else {
          self::processUndoTurn();
        }
        return;
      }

      if ($state['type'] === "multipleactiveplayer") {
          // Make sure player is in a non blocking status for role turn
          if ( $statename == 'setupChoices' ) {
            $player = self::getObjectFromDB( "SELECT board_nb, board_choice_1 FROM player WHERE player_id=$plId" );
            $boardNb = $player['board_nb'];
            if ( $boardNb === null ) {
              $boardNb = $player['board_choice_1'];
              self::DbQuery( "UPDATE player SET board_nb=$boardNb WHERE player_id=$plId" );
              self::notifyPlayer( $plId, 'playerEstate', '', [
                                                'plId' => $plId,
                                                'plEstSpaces' => $this->estateSpaces[$boardNb],
                                                'board_nb' => $boardNb,
                                                ] );
            }
            $castleSpace = 0;
            while ( $this->estateSpaces[$boardNb][$castleSpace]['type'] != 'castle' && $castleSpace < 37 ) {
              $castleSpace++;
            }
            if ( $castleSpace > 36 ) {
              // We had a problem...
              // (that should never have happened)
              // We must fix it even if it's dirty (a castle not on a castle space), anyway it's
              // for a zombie player, and I hope noone will ever continue a game in which a player
              // left before the beginning of the game...
              $castleSpace = 18;
            }
            $castle = self::getObjectFromDB( "SELECT id, sprite_pos FROM tiles WHERE location_arg='castle' LIMIT 1" );
            self::DbQuery( "UPDATE tiles SET location='estate', location_arg=$castleSpace, player_id=$plId WHERE id=".$castle['id'] );
            self::notifyPlayer( $plId, 'startingCastleplaced', '', [ 'castle' => [
                                                                      'id' => $castle['id'],
                                                                      'sprite_pos' => $castle['sprite_pos'],
                                                                      'location' => 'estate',
                                                                      'location_arg' => $castleSpace,
                                                                      'player_id' => $plId,
                                                                    ] ] );
            $this->gamestate->setPlayerNonMultiactive( $plId, 'castleChosen' );
          }
          return;
      }

      throw new VisibleSystemException( "Zombie mode not supported at this game state: ".$statename );
  }

///////////////////////////////////////////////////////////////////////////////////:
////////// DB upgrade
//////////

    /*
        upgradeTableDb:

        You don't have to care about this until your game has been published on BGA.
        Once your game is on BGA, this method is called everytime the system detects a game running with your old
        Database scheme.
        In this case, if you change your Database scheme, you just have to apply the needed changes in order to
        update the game database and allow the game to continue to run with your new version.

    */

  function upgradeTableDb( $from_version ) {
    // $from_version is the current version of this game database, in numerical form.
    // For example, if the game was running with a release of your game named "140430-1345",
    // $from_version is equal to 1404301345

    // Example:
//        if( $from_version <= 1404301345 )
//        {
//            // ! important ! Use DBPREFIX_<table_name> for all tables
//
//            $sql = "ALTER TABLE DBPREFIX_xxxxxxx ....";
//            self::applyDbUpgradeToAllDB( $sql );
//        }
//        if( $from_version <= 1405061421 )
//        {
//            // ! important ! Use DBPREFIX_<table_name> for all tables
//
//            $sql = "CREATE TABLE DBPREFIX_xxxxxxx ....";
//            self::applyDbUpgradeToAllDB( $sql );
//        }
//        // Please add your future database scheme changes here
  }
}
