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
 * castlesofburgundy.view.php
 *
 * This is your "view" file.
 *
 * The method "build_page" below is called each time the game interface is displayed to a player, ie:
 * _ when the game starts
 * _ when a player refreshes the game page (F5)
 *
 * "build_page" method allows you to dynamically modify the HTML generated for the game interface. In
 * particular, you can set here the values of variables elements defined in castlesofburgundy_castlesofburgundy.tpl (elements
 * like {MY_VARIABLE_ELEMENT}), and insert HTML block elements (also defined in your HTML template file)
 *
 * Note: if the HTML of your game interface is always the same, you don't have to place anything here.
 *
 */

require_once( APP_BASE_PATH."view/common/game.view.php" );

class view_castlesofburgundy_castlesofburgundy extends game_view {
  function getGameName() {
      return "castlesofburgundy";
  }
  function build_page( $viewArgs ) {
    // Get players & players number
    $players = $this->game->loadPlayersBasicInfos();
    $players_nbr = count( $players );

    /*********** Place your code below:  ************/

    $this->tpl['FINAL_SCORING'] = self::_("Final scoring");
    $this->tpl['TILE_HELP_SECTION'] = self::_("Tile help section");
    $this->tpl['TILE_HELP_CLICK_TO_DISPLAY'] = self::_("Click on a tile to display help text");
    $this->tpl['HELP'] = self::_("Help");
    $this->tpl['DISCARDED_TILES_SECTION'] = self::_("Discarded tiles section");
    $this->tpl['PHASE A'] = self::_("Phase A");
    $this->tpl['PHASE B'] = self::_("Phase B");
    $this->tpl['PHASE C'] = self::_("Phase C");
    $this->tpl['PHASE D'] = self::_("Phase D");
    $this->tpl['BEIGE'] = self::_("Buildings (beige)");
    $this->tpl['YELLOW'] = self::_("Yellow tiles (yellow)");
    $this->tpl['DGREEN'] = self::_("Castles (dark green)");
    $this->tpl['GREY'] = self::_("Mines (grey)");
    $this->tpl['BLUE'] = self::_("Ships (blue)");
    $this->tpl['LGREEN'] = self::_("Animals (light green)");

    $this->page->begin_block( "castlesofburgundy_castlesofburgundy", "goodsRound" );
    for ( $round=1;$round<=5;$round++ ) {
        $this->page->insert_block( "goodsRound", array( 
                                                "ROUND" => $round,
                                              ) );
    }

    $this->page->begin_block( "castlesofburgundy_castlesofburgundy", "plShipOrder" );
    foreach ( $players as $player ) {
        $this->page->insert_block( "plShipOrder", array( 
                                                "PLAYER_ID" => $player['player_id'],
                                                "PLAYER_NAME" => $player['player_name'],
                                                "PLAYER_COLOR" => $player['player_color'],
                                              ) );
    }

    $this->page->begin_block( "castlesofburgundy_castlesofburgundy", "mainBoardSpace" );
    foreach ( $this->game->mainBoardSpaces as $spaceId => $space ) {
      if ( $space['nbPl'] <= $players_nbr ) {
        // For 3 players, center the 3 player space and display a half dark green half grey space in depot 6
        $left = ( $players_nbr==3 && ($spaceId==0 || $spaceId==15) && isset($space['left3pl']) ) ?
                $space['left3pl'] : $space['left'];
        $top = ( $players_nbr==3 && in_array( $spaceId, array(0,5,9,15,16,20) ) && isset($space['top3pl']) ) ?
                $space['top3pl'] : $space['top'];
        $spaceColor = ( $spaceId==20 && $players_nbr==3 ) ? 'dgreengrey' : $space['color'];
        $this->page->insert_block( "mainBoardSpace", array( 
                                                    "SPACE_ID" => $spaceId,
                                                    "COLOR" => $spaceColor,
                                                    "BLACKORNUMB" => $spaceId<24 ? 'numbered' : 'black',
                                                    "LEFT" => $left,
                                                    "TOP" => $top,
                                                  ) );
      }
    }

    $this->page->begin_block( "castlesofburgundy_castlesofburgundy", "goodsZone" );
    $this->page->begin_block( "castlesofburgundy_castlesofburgundy", "goodsDepot" );
    for ( $depot=1;$depot<=6;$depot++ ) {
        $this->page->reset_subblocks( "goodsZone" );
        for ( $nb=0;$nb<=5;$nb++ ) {
            $this->page->insert_block( "goodsZone", array( 
                                                "NB" => $nb,
                                                "DEPOT" => $depot,
                                              ) );
        }
        $this->page->insert_block( "goodsDepot", array( 
                                                "DEPOT" => $depot,
                                              ) );
    }

    $this->page->begin_block( "castlesofburgundy_castlesofburgundy", "orderTrackSpot" );
    for ( $spotNb=0;$spotNb<=6;$spotNb++ ) {
        $this->page->insert_block( "orderTrackSpot", array( 
                                                "NB" => $spotNb,
                                              ) );
    }


    $this->page->begin_block( "castlesofburgundy_castlesofburgundy", "playerSpace" );
    $this->page->begin_block( "castlesofburgundy_castlesofburgundy", "playerBoard" );
    foreach ( $players as $player ) {
        $this->page->reset_subblocks( "playerSpace" );
        for ( $spaceId=0; $spaceId<=36; $spaceId++ ) {
            $spacePos = $this->game->estateSpacesCoords[$spaceId];
            $this->page->insert_block( "playerSpace", array(
                                                    "PLAYER_ID" => $player['player_id'],
                                                    "SPACE_ID" => $spaceId,
                                                    "LEFT" => $spacePos['left'],
                                                    "TOP" => $spacePos['top'],
                                                  ) );
        }
        $this->page->insert_block( "playerBoard", array( 
                                                "PLAYER_ID" => $player['player_id'],
                                                "PLAYER_NAME" => $player['player_name'],
                                                "PLAYER_COLOR" => $player['player_color'],
                                              ) );
    }

    /*********** Do not change anything below this line  ************/
  }
}
