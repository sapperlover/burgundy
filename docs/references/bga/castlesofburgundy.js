/**
 *------
 * BGA framework: © Gregory Isabelli <gisabelli@boardgamearena.com> & Emmanuel Colin <ecolin@boardgamearena.com>
 * CastlesOfBurgundy implementation by fafa (with a little help from Nick Baker) - in public domain (all rights abandoned)
 *
 * This code has been produced on the BGA studio platform for use on http://boardgamearena.com.
 * See http://en.boardgamearena.com/#!doc/Studio for more information.
 * -----
 *
 * castlesofburgundy.js
 *
 * CastlesOfBurgundy user interface script
 * 
 * In this file, you are describing the logic of your user interface, in Javascript language.
 *
 */

define([
    "dojo","dojo/_base/declare",
    "ebg/core/gamegui",
    "ebg/counter",
    "ebg/zone",
    g_gamethemeurl + "/modules/castlesofburgundy_data.js",
],
function (dojo, declare, gamegui, counter, zone, Cob_dat ) {
return declare("bgagame.castlesofburgundy", ebg.core.gamegui, {
  constructor: function(){

    // Here, you can init the global variables of your user interface

    // Various game pieces dimensions
    this.playAreaZoom = 1;// Will be overriden with user pref at the end of setup 
    this.goodsSize = 40;
    this.discSize = 25;
    this.dieSize = 35;
    //this.buttonSize = 20;
    this.mainBoardWidth = 586;
    this.mainBoardHeight = 585;
    this.availableBoardWidth = 352.3;
    this.availableBoardHeight = 316.3;
    this.plBoardWidth = 361;
    this.plBoardHeight = 508;
    this.tileWidth = 50;
    this.tileHeight = 56;
    this.orderFontSize = 14;
    this.helpFontSize = 20;
    this.helpColorblindFontSize = 10;
    this.buttonFontSize = 14;
    this.plBoardNumberFontSize = 14;
    this.soldGoodsNumberFontSize = 24;
    this.plBoardCountersFontSize = 20;
    this.borderWidth2 = 2;
    this.borderWidth3 = 3;
    this.numRowsInTileSprites = 10; // This may change if we add expansions with new tiles

    // Zones (BGA Zone component) to display stacked order track discs (1 Zone per spot)
    this.orderTrackZones = [];
    for ( var nb = 0; nb <= 6; nb++  ) {
        this.orderTrackZones[nb] = new ebg.zone();
    }
    // For various other Zones
    this.goodsMainDepots = { 1:[], 2:[], 3:[], 4:[], 5:[], 6:[] };
    this.goodsPlStorage = {};

    // Various 
    this.selectedDie = 0;
    this.selectedTile = null;
    this.nbToSelect = null;
    this.hasKnowledge6 = false;
    this.resetClientStateArgs();
    this.mbHelpMax = 4;
    this.mbHelpCurrent = 0;
    this.prefsWithRadioButtons = [ 102, 100, 103, 104, 200 ];// List of ids of user preferences that need radio buttons in
                                    // settings menu. This list is ordered in the order we want
                                    // preferences to be displayed in the menu.

  },

  /*
      setup:
      
      This method must set up the game user interface according to current game situation specified
      in parameters.
      
      The method is called each time the game interface is displayed to a player, ie:
      _ when the game starts
      _ when a player refreshes the game page (F5)
      
      "gamedatas" argument contains all datas retrieved by your "getAllDatas" PHP method.
  */

  setup: function( gamedatas ) {
    this.cob_data = new Cob_dat( gamedatas.b1stEdition );

    // Create Zones onto order track spots, to display piles of discs
    for ( var nb = 0; nb <= 6; nb++ ) {
      this.orderTrackZones[nb].create( this, 'ordertrack_'+nb, this.discSize, this.discSize );
      this.orderTrackZones[nb].setPattern( 'custom' );
      this.orderTrackZones[nb].itemIdToCoords = function( i ) {
        return { x:this.item_width*i/15, y:this.item_height*i/(-3.5), w:this.item_width, h:this.item_height };
      };
    }

    if ( ! this.isSpectator ) {
      let plId = this.player_id;
      let pl = gamedatas.players[plId];
      this.tileBoughtThisTurn = pl.tile_bought;
      this.boardChosen = (pl.board_nb !== null);
      // Dialog for players who can't display tooltips, will be shown if players click on their sold goods space
      this.mySoldGoods = new ebg.popindialog();
      // Place current player's board in first position of the players' boards
      dojo.place( 'player_block_'+plId, 'main_board', 'after' );
      dojo.addClass( 'cob_player_board_'+plId, 'my_board' );
      // Add a discard button shown only when useful
      dojo.place( '<div id="discardButton" class="bgabutton bgabutton_blue">'+
                  _('Discard a tile')+'</div>', 'cob_player_board_'+plId, 'first' );
      dojo.connect( $('discardButton'), 'onclick', this, 'onDiscardTile' );
      if ( gamedatas.setupOption == 1 ) {
        // We don't set board nbs in choose board buttons now, we set them in onEnteringState(setupChoices),
        // just in case we implement something some day that needs a player action *before* stSetupVariant
        // (because in this case, pl.board_choice_n would be null before stSetupVariant)
        dojo.connect( $('avBoardButton_1'), 'onclick', this, 'onChooseBoard' );
        dojo.connect( $('avBoardButton_2'), 'onclick', this, 'onChooseBoard' );
      }
    }

    // Place Zones in goods depots, to stack identical goods tiles
    for ( var depot = 1; depot <= 6; depot++ ) {
      for ( var nb = 0; nb <= 5; nb++ ) {
        this.goodsMainDepots[depot][nb] = new ebg.zone();
        this.goodsMainDepots[depot][nb].create( this, 'depot_zone_'+depot+'_'+nb,
                                                this.goodsSize, this.goodsSize );
        this.goodsMainDepots[depot][nb].item_margin = 4;
        this.goodsMainDepots[depot][nb].setPattern( 'custom' );
        this.goodsMainDepots[depot][nb].itemIdToCoords = function( i ) {
          return { x:this.item_margin*i, y:this.item_margin*(-i), w:this.item_width, h:this.item_height };
        }
      }
    }

    // Show the phase we're in (a circle around the phase letter on the main board)
    if ( gamedatas.phase != 0 ) {
      dojo.addClass( 'phase'+gamedatas.phase, 'currentPhase' );
    }

    if ( gamedatas.whiteDie != 0 ) {
      this.setDieBgPos( 'whiteDie', gamedatas.whiteDie, 'ffffff' );
    }
    else {
      dojo.style( 'whiteDie', 'visibility', 'hidden' );
    }

    // Images
//     switch(this.bga.userPreferences.get(104)) {
//       case 1:
//         var edString = gamedatas.b1stEdition ? '1st' : '2019';
//         var exclEdString = gamedatas.b1stEdition ? '2019' : '1st';
//         dojo.addClass( dojo.doc.documentElement, 'cob_'+edString+'Ed' );
//         break;
//       case 2:
//         var exclEdString = '2019'; // No need to add class to ebd-body, done with cssPref
//         break;
//       case 3:
//         var exclEdString = '1st'; // Ditto
//         break;
//     }
    if (this.bga.userPreferences.get(104) == 1 ) {
      var edString = gamedatas.b1stEdition ? '1st' : '2019';
      var exclEdString = gamedatas.b1stEdition ? '2019' : '1st';
      dojo.addClass( dojo.doc.documentElement, 'cob_'+edString+'Ed' );
    }
    else if (this.bga.userPreferences.get(104) == 2 ) {
      var exclEdString = '2019'; // No need to add class to ebd-body, done with cssPref
    }
    else if (this.bga.userPreferences.get(104) == 3 ) {
        var exclEdString = '1st'; // Ditto
    }
    dojo.addClass( 'ebd-body', 'cob_'+gamedatas.nbPlayers+'p' );
    this.dontPreloadImage( 'tiles'+exclEdString+'.png' );
    this.dontPreloadImage( 'goods'+exclEdString+'.jpg' );
    this.dontPreloadImage( 'mbHelp'+exclEdString+'.png' );
    // Different bonus tile images according to player count is available only for 2019 edition.
    this.dontPreloadImage( 'bonusTiles_2019_2p.png' );
    this.dontPreloadImage( 'bonusTiles_2019_3p.png' );
    this.dontPreloadImage( 'bonusTiles_2019_4p.png' );
    if ( this.bga.userPreferences.get(104) == 3 || (this.bga.userPreferences.get(104) == 1 && ! gamedatas.b1stEdition) ) {
      this.dontPreloadImage( 'bonusTiles_1st.jpg' );
      this.ensureSpecificGameImageLoading( ['bonusTiles_2019_'+gamedatas.nbPlayers+'p.png'] );
    }

    // Players
    for( var player_id in gamedatas.players ) {
      var player = gamedatas.players[player_id];
      // Set up player info on panel and on player board
      this.placePlBoardItem( 'workers', player_id );
      this.placePlBoardItem( 'silverlings', player_id );
      this.updateWorkers( player_id, player.nb_workers );
      this.updateSilverlings( player_id, player.nb_silverlings );
      this.updateSoldGoods( player_id, player.soldGoods );
      $('plBdNumber_'+player_id).innerHTML = player.board_nb;

      // build player estate background with player.estateSpaces only if already defined
      if ( player.estateSpaces ) {
        this.placeEstSpBg( player_id, player.estateSpaces );
      }

      // Dice
      for ( var dieNb = 1; dieNb <= 2; dieNb++ ) {
        // During game setup choices, before first roll, die value is 0, so bg pos will be -20%,
        // thus showing a 6, but dice are hidden by css during game setup. 
        var dieDivId = 'die_'+player.id+'_'+dieNb;
        this.setDieBgPos( dieDivId, player['die_'+dieNb], player.color );
        if ( player_id == this.player_id ) {
          dojo.connect( $(dieDivId), 'onclick', this, 'onChooseDie' );
        }
        if ( player['die_'+dieNb+'_used'] == 1 ) {
          dojo.replaceClass( dieDivId, 'cob_used', 'cob_available' );
        }
      }
      // Will be useless and deleted in next version
      if ( player_id == this.player_id && player.die_chosen ) {
        dojo.addClass( 'die_'+player_id+'_'+player.die_chosen, 'cob_selected' );
      }

      // Create Zones onto goods storage to stack identical goods tiles
      this.goodsPlStorage[player.id] = [];
      for ( var nb = 0; nb <= 2; nb++ ) {
        this.goodsPlStorage[player.id][nb] = new ebg.zone();
        this.goodsPlStorage[player.id][nb].create( this, 'goods_storage_'+player.id+'_'+nb,
                                                    this.goodsSize, this.goodsSize );
        this.goodsPlStorage[player.id][nb].item_margin = 4;
        this.goodsPlStorage[player.id][nb].setPattern( 'custom' );
        this.goodsPlStorage[player.id][nb].itemIdToCoords = function( i ) {
          return { x:this.item_margin*i, y:this.item_margin*(-i), w:this.item_width, h:this.item_height };
        };
      }
      // Place order track discs
      dojo.place( this.format_block( 'jstpl_disc',
                                     { plId: player.id, color: player.color } ),
                  'ordertrack' );
      this.orderTrackZones[player.ship_position].placeInZone(
                                                    'ordertrack_disc_'+player.id,
                                                    player.ship_level );
      dojo.style( 'ordertrack_disc_'+player_id, 'zIndex', player.ship_level ); //temp <- why temp?

      if ( player.die_1_used==1 && player.die_2_used==1 && player.id!==this.getActivePlayerId() ) { // Or turn_order < active player turn order? or turn_played column in player table?
        dojo.addClass( 'turn_played_'+player.id, 'visible' );
      }
      dojo.connect( $('move_up_button_'+player.id), 'onclick', this, 'moveUpPlBoard' );

      for ( var divName in this.cob_data.ttText.plTtDivs ) {
        var ttStrings = this.cob_data.ttText.plTtDivs[divName];
        this.addTooltip( divName+'_'+player.id, ttStrings.name, ttStrings.descr );
      }
    }

    // Order pl_ship_order divs under turn order track (useful for color blind players who might
    // not see whose disc is where)
    for( var shipOrder = 1; shipOrder <= gamedatas.nbPlayers; shipOrder++ ) {
      dojo.place( 'pl_ship_order_'+gamedatas.shipOrder[shipOrder], 'ship_order_ctnr', shipOrder-1 );
    }

    // Place goods and tiles
    for ( var i in gamedatas.goods ) {
      this.placeGoods( gamedatas.goods[i] );
    }
    if ( ! this.isSpectator ) {
      dojo.query( '.cob_space .clickzone', 'estSpaces_'+this.player_id ).
            connect( 'onclick', this, 'onAddTileToEstate' );
    }
    for ( var i in gamedatas.tiles ) {
      this.placeTile( gamedatas.tiles[i] );
      if ( gamedatas.tiles[i].id == 61
            && gamedatas.tiles[i].location == 'estate'
            && gamedatas.tiles[i].player_id == this.player_id ) {
        this.hasKnowledge6 = true;
      }
    }

    // Bonus tiles
    for ( var i in gamedatas.bonusTiles ) {
      var bonTile = gamedatas.bonusTiles[i];
      if ( bonTile.location === null ) {
        var dest = 'bonus_tiles_ctnr';
      }
      else {
        var dest= 'player_board_'+bonTile.location;
      }
      var size = (bonTile.id<6) ? 'large' : 'small';
      dojo.place( this.format_block( 'jstpl_bonusTile', 
                                    { id: bonTile.id,
                                      size: size,
                                    } ), dest );
      // Tooltip for colorblind
      //this.addTooltip( 'bonTile_'+bonTile.id, gamedatas.trsl[bonTile.type], '' );
      this.addTooltip( 'bonTile_'+bonTile.id, _(bonTile.type), '' );
    }

    if ( gamedatas.scoreTable ) {
      this.buildFinalScoringTable( gamedatas.scoreTable );
    }

    for ( var nodeId in this.cob_data.ttText.uniqueTtDivs ) {
      var ttStrings = this.cob_data.ttText.uniqueTtDivs[nodeId];
      this.addTooltip( nodeId, ttStrings.name, ttStrings.descr );
    }
    var actionHelpTooltip = '<div class="cob_actionHelp ah_ttip"></div>';
    this.addTooltipHtmlToClass( 'ah_onBoard', actionHelpTooltip, 800 );
    for ( let i=0; i<=7; i++ ) {
      let html = this.getTooltipHtml( i );
      this.addTooltipHtml( 'help_mboard_item_'+i, html, 500 );
    }

    // Help window and discarded tiles (hidden by default) for devices that can't display tooltips
    dojo.query( '.additionalSection_title', 'game_play_area' ).connect( 'onclick', this, 'showHideAdditionalSection' );
    // Here we display the tiles that can be clicked to display this specific tile's help
    // text (displayed by showTileHelp()).
    // 0 to 7: buildings; 42, 44, 46: castle, mine, ship; 68: generic animal; 69: generic yellow, used to display all yellow tiles
    [0,1,2,3,4,5,6,7,42,44,46,68].forEach( function( spritePos ) {
      this.placeNoTooltipHelpTile( spritePos, 'help_noTooltip_selector_allButYellowTiles', 'showTileHelp' );
    }, this );
    // Display a generic yellow tile that can be clicked to display all individual yellow
    // tiles (that are hidden by default, because it would take a lot of space)
    this.placeNoTooltipHelpTile( 69, 'help_noTooltip_selector_allButYellowTiles', 'showYellowTiles' );
    // ... And individual yellow tiles
    for ( let spritePos=16; spritePos<=41; spritePos++ ) {
      this.placeNoTooltipHelpTile( spritePos, 'help_noTooltip_selector_yellowTiles', 'showTileHelp' );
    }

    this.setupPreference();

    if ( ! this.isSpectator ) {
      dojo.connect( $( 'takeWorkers_button_'+this.player_id ), 'onclick', this, 'onTakeWorkers' );
      dojo.query( '.goods_depot_clickzone', 'mb_spaces_depots_ctnr' ).connect( 'onclick', this, 'onClickDepot' );
      dojo.connect( $( 'goods_sold_'+this.player_id ), 'onclick', this, 'showSoldGoods' ); // for players who can't display tooltips
      dojo.connect( $( 'goods_sold_number_'+this.player_id ), 'onclick', this, 'showSoldGoods' );
    }
    dojo.connect( $(help_mboard_button_prev), 'onclick', this, 'switchMbHelp' );
    dojo.connect( $(help_mboard_button_next), 'onclick', this, 'switchMbHelp' );
    
    this.playAreaZoom = this.bga.userPreferences.get(101) / 10;
    this.resizeBoards();
    //this.default_viewport = "width=" + 600*this.playAreaZoom;// set in resizeBoards()
    this.onScreenWidthChange();

    // Settings menu in player panel
    try { // Just in case dojo.query doesn't return a node for spectator div (Why isn't there an id in this div?)
      var settingsDestDiv = this.isSpectator ? dojo.query( '.spectator-mode .roundedboxinner', 'right-side-first-part' )[0] 
      : 'player_board_'+this.player_id;
      dojo.place( this.format_block( 'jstpl_plPanelSettingsButton', {} ),
                  settingsDestDiv,
                  'last',
      );
      dojo.connect( $('plPanelSettings_button'), 'onclick', this, 'showPlPanelSettings' );
    }
    catch(e) {
      console.error('Error when trying to build and place settings block in player or spectator panel. ', e.stack);
    }
    this.plPanelSettings = new ebg.popindialog();
    this.plPanelSettings.bCloseIsHiding = true;
    this.plPanelSettings.create('plPanelSettings');
    this.plPanelSettings.setTitle(_('Display settings'));
    this.plPanelSettings.setContent( this.format_block( 'jstpl_plPanelSettingsContent', {} ) ); // No need for
                                          // a format_block at the moment, but there could be variables later.
    $('zoomLevelLabel').innerHTML = _(this.cob_data.prefStrings[101].name);
    $('zoomLevelValue').innerHTML = this.bga.userPreferences.get(101);
    dojo.query( '.cob_zoomButton', 'plPanelSettings_content' ).connect( 'onclick', this, 'onClickZoomLevel' );
    // Place radio buttons for user preferences controlled by radio buttons (i.e. not zoom
    // level, which is controlled by -/+ buttons), and connect them to onChangeCobPrefMenu(),
    // so that BGA's user preferences system is triggered when a change is done by a player
    // on these buttons.
    this.prefsWithRadioButtons.forEach( function( prefId ) {
      let pref = this.prefs[ prefId ];
      let prefStrings = this.cob_data.prefStrings[prefId];
      dojo.place( this.format_block( 'jstpl_plPanPref', {prefId: prefId} ), 'plPanelSettings_content', 'last' );
      // One of the preferences processed in this forEach loop is special: it's a preference from
      // the BGA framework ("Display tooltips", id 200), so the translated strings must be taken
      // from the framework, not for the game-specific files.
      $('plPanPref_'+prefId+'_label').innerHTML = 
                                      ( prefId >= 200 ) ? 
                                      __( 'lang_mainsite', pref.name ) :
                                      _( prefStrings.name );
      for ( var i in pref.values ) {
        // See comment above
        let label = ( prefId >= 200 ) ? 
                __( 'lang_mainsite', pref.values[i].name ) :
                _( prefStrings.values[i].name );
        dojo.place( this.format_block( 
          'jstpl_prefChoice',
            {
              inpName: 'inpName_'+prefId,
              inpValue: 'prefs_'+prefId+'_'+i,
              checked: pref.value == i ? 'checked' : '',
              label: label,
            }
          ),
          'plPanPref_'+prefId+'_choices'
        );
        dojo.connect( $('cob_prefs_'+prefId+'_'+i), 'onchange', this, 'onChangeCobPrefMenu' );
      }
    }, this );

    // Remove

    // Setup game notifications to handle (see "setupNotifications" method below)
    this.setupNotifications();

  },

  ///////////////////////////////////////////////////
  //// Game & client states

  // onEnteringState: this method is called each time we are entering into a new game state.

  onEnteringState: function( stateName, args ) {
    var gamestate = this.gamedatas.gamestate;
    switch( stateName ) {
      case 'setupChoices':
        if ( this.gamedatas.setupOption == 1 && ! this.isSpectator ) {
          let pl = this.gamedatas.players[this.player_id];
          this.placeAvBoardsSpBg();
          $('avBoardButton_1').innerHTML = _('board')+' '+pl.board_choice_1;
          $('avBoardButton_2').innerHTML = _('board')+' '+pl.board_choice_2;
          if ( ! this.boardChosen ) {
            dojo.style( 'availableBoards', 'display', 'block' );
          }
        }
        if ( this.boardChosen ) {
          this.gamedatas.gamestate.descriptionmyturn = gamestate.descriptionmyturnCastle;
          this.updatePageTitle();
        }
        break;
      case 'newRound':
        this.tileBoughtThisTurn = "0";
        break;
      case 'playerAction':
        if ( this.isCurrentPlayerActive() ) {
          //dojo.addClass( 'estSpaces_'+this.player_id, 'highlightNonObvious' );
          dojo.query( '.cob_space.numbered', 'mb_spaces_depots_ctnr' ).addClass( 'highlightNonObvious' );
          dojo.query( '.goods_storage_ctnr', 'cob_player_board_'+this.player_id ).addClass( 'highlightNonObvious' );
          if ( this.checkPossibleToBuy() ) {
            this.highlightBuyableTiles();
            //dojo.query( '.black .tile', 'mb_spaces_depots_ctnr' ).addClass( 'cob_possible' );
          }
          else {
            this.gamedatas.gamestate.descriptionmyturn = gamestate.descriptionmyturnWithoutBuy;
            this.updatePageTitle();
          }
          if ( args.args.discardPossible ) {
            dojo.style( 'discardButton', 'visibility', 'visible' );
          }
        }
        break;
      case 'client_chooseDiscard':
        dojo.query( '.cob_space.storage .tile_real', 'cob_player_board_'+this.player_id ).addClass( 'cob_possible' );
        // Should I remove highlightNonObvious from storage spaces in client_chooseDiscard?
        // Or should I remove it from storage spaces in .tpl, and add it only when necessary?
        break;
      case 'client_takeOrBuyPostDiscard':
        dojo.query( '.cob_space.numbered', 'mb_spaces_depots_ctnr' ).addClass( 'highlightNonObvious' );
        if ( this.selectedDie !== 0 ) {
          this.gamedatas.gamestate.descriptionmyturn = gamestate.descriptionmyturnDieChosen;
        }
        else if ( this.checkPossibleToBuy() ) {
          this.highlightBuyableTiles();
          //dojo.query( '.black .tile', 'mb_spaces_depots_ctnr' ).addClass( 'cob_possible' );
        }
        else {
          this.gamedatas.gamestate.descriptionmyturn = gamestate.descriptionmyturnWithoutBuy;
        }
        this.updatePageTitle();
        break;
      case 'client_buyOnlyPostDiscard':
        this.highlightBuyableTiles();
        //dojo.query( '.black .tile', 'mb_spaces_depots_ctnr' ).addClass( 'cob_possible' );
        break;
      case 'chooseDepot':
        if ( this.isCurrentPlayerActive() ) {
          dojo.query( '.goods_depot_clickzone', 'mb_spaces_depots_ctnr' ).style( 'display', 'block' );
        }
        break;
      case 'client_choose2ndDepot':
        let adj1 = ( this.clientStateArgs.depot1 % 6 ) + 1;
        let adj2 = ( ( this.clientStateArgs.depot1 + 4 ) % 6 ) + 1;
        dojo.style( 'goods_depot_clickzone_'+adj1, 'display', 'block' );
        dojo.style( 'goods_depot_clickzone_'+adj2, 'display', 'block' );
        break;
      case 'chooseGoods':
        if ( this.isCurrentPlayerActive ) {
          this.nbToSelect = args.args.nbToSelect;
          // Place goods to select in title block, before buttons
          var titleHtml = '';
          for ( var type in args.args.goodsToChooseAmong ) {
            var nbOfGoods = args.args.goodsToChooseAmong[type];
            titleHtml += this.format_block( 'jstpl_goods_choice', { type: type, nb: nbOfGoods } );
          }
          this.gamedatas.gamestate.descriptionmyturn += titleHtml;
          this.updatePageTitle();
          dojo.query( '.goods_choice', 'pagemaintitletext').connect( 'onclick', this, 'onSelectGoods' );
        }
        break;
      case 'advPlaceTile':
        if ( this.isCurrentPlayerActive() ) {
          // cob_possible css class to possible tiles in storage
          this.addSelectableTilesInStorage( args.args.possibleMoves[0].placeTile );
          if ( ! this.gamedatas.b1stEdition && this.checkPossibleToBuy() ) {
            this.highlightBuyableTiles();
            //dojo.query( '.black .tile', 'mb_spaces_depots_ctnr' ).addClass( 'cob_possible' );
            this.gamedatas.gamestate.descriptionmyturn = gamestate.descriptionmyturnWithBuy;
          }
          this.updatePageTitle();
        }
        break;
      case 'castleAdvAction':
        if ( this.isCurrentPlayerActive() ) {
          let possibleMoves = args.args.possibleMoves[0];
          dojo.addClass( 'takeWorkers_button_'+this.player_id, 'cob_possible' );
          for ( var i in possibleMoves.takeTile.tiles ) {
            dojo.addClass( 'tile_'+i, 'cob_possible' );
          }
          for ( var tileInStorage in possibleMoves.placeTile ) {
            if ( Object.keys(possibleMoves.placeTile[tileInStorage]).length > 0 ) {
              dojo.addClass( 'tile_'+tileInStorage, 'cob_possible' );
            }
          }
          for ( var storage in possibleMoves.sellGoods ) {
            this.addPossibleSellGoods( storage );
          }
          if ( ! this.gamedatas.b1stEdition && this.checkPossibleToBuy() ) {
            this.highlightBuyableTiles();
            //dojo.query( '.black .tile', 'mb_spaces_depots_ctnr' ).addClass( 'cob_possible' );
            this.gamedatas.gamestate.descriptionmyturn = gamestate.descriptionmyturnWithBuy;
            this.updatePageTitle();
          }
        }
        break;
      case 'advTakeTile':
        if ( this.isCurrentPlayerActive() ) {
          dojo.query( '.cob_space.numbered', 'mb_spaces_depots_ctnr' ).addClass( 'highlightNonObvious' );
          for ( var i in args.args.possibleTiles ) {
            dojo.addClass( 'tile_'+args.args.possibleTiles[i], 'cob_possible' );
          }
        }
        break;
      case 'advSellGoods':
        if ( this.isCurrentPlayerActive() ) {
          for ( let storage=0; storage<3; storage++ ) {
            // Only if not empty
            let goods = dojo.query( '.goods_real', 'goods_storage_'+this.player_id+'_'+storage );
            if ( goods.length > 0 ) {
              this.addPossibleSellGoods( storage );
            }
          }
        }
        break;
      case 'confirmTurn':
        if ( this.isCurrentPlayerActive() ) {
          if ( ! this.checkPossibleToBuy() ) {
            this.gamedatas.gamestate.descriptionmyturn = gamestate.descriptionmyturnWithoutBuy;
            this.updatePageTitle();
          }
          else {
            this.highlightBuyableTiles();
            //dojo.query( '.black .tile', 'mb_spaces_depots_ctnr' ).addClass( 'cob_possible' );
            if ( args.args.discardPossible ) {
              dojo.style( 'discardButton', 'visibility', 'visible' );
            }
          }
        }
        break;
      case 'finalScoring':
      case 'gameEnd':
        dojo.style( 'finalScoring', 'display', 'block' );
        break;
      case 'dummmy':
        break;
    }
  },

  // onLeavingState: this method is called each time we are leaving a game state.

  onLeavingState: function( stateName ) {
    switch( stateName ) {
      case 'client_chooseSilvOrWorkers':
        this.clientStateArgs.tileClickedId = null;
        break;
      case 'playerAction':
      case 'client_takeOrBuyPostDiscard':
      case 'client_buyOnlyPostDiscard':
        if ( ! this.isSpectator ) {
          dojo.style( 'discardButton', 'visibility', '' );
        }
        if ( this.isCurrentPlayerActive() ) {
          // These two methods are also triggered in the notifs of player actions and in
          // notif_undoTurn (because it's better looking to remove these borders and items
          // before the tiles move), but it's safer to have them here too instead of in
          // notif_advantageRefused, in case we ever implement something that makes us leave
          // playerAction without these notifs.
          this.cancelSelectedTileToPlace();
          this.cancelDieSelectedEffects();
          dojo.query( '.tile', 'mb_spaces_depots_ctnr' ).removeClass( 'cob_possible' );// For tiles in black depot
          dojo.query( '.cob_space.numbered', 'mb_spaces_depots_ctnr' ).removeClass( 'highlightNonObvious' );
          dojo.query( '.goods_storage_ctnr', 'cob_player_board_'+this.player_id ).removeClass( 'highlightNonObvious' );
        }
        break;
      case 'client_chooseDiscard':
        dojo.query( '.cob_space.storage .tile_real', 'cob_player_board_'+this.player_id ).removeClass( 'cob_possible' );
        break;
      case 'client_choose2ndDepot':
        this.resetClientStateArgs();
        // no break, continue to hide goods depot clickzones
      case 'chooseDepot':
        if ( this.isCurrentPlayerActive() ) {
          dojo.query( '.goods_depot_clickzone', 'mb_spaces_depots_ctnr' ).style( 'display', '' );
        }
        break;
      case 'confirmTurn':
        if ( ! this.isSpectator ) {
          dojo.style( 'discardButton', 'visibility', '' );
          if ( this.isCurrentPlayerActive() ) {
            dojo.query( '.tile', 'mb_spaces_depots_ctnr' ).removeClass( 'cob_possible' );
          }
        }
        break;
      case 'advTakeTile':
        if ( this.isCurrentPlayerActive() ) {
          // This is already done when a tile has been taken, but not when undoing or refusing the advantage
          dojo.query( '.tile', 'mb_spaces_depots_ctnr' ).removeClass( 'cob_possible' );
          dojo.query( '.cob_space.numbered', 'mb_spaces_depots_ctnr' ).removeClass( 'highlightNonObvious' );
        }
        break;
      case 'advPlaceTile':
      case 'castleAdvAction':
      case 'advSellGoods':
        if ( this.isCurrentPlayerActive() ) {
          this.cancelSelectedTileToPlace();
          this.cancelDieSelectedEffects();
          dojo.query( '.tile', 'mb_spaces_depots_ctnr' ).removeClass( 'cob_possible' );
        }
        break;
      case 'dummmy':
        break;
    }
  },

  // onUpdateActionButtons: in this method you can manage "action buttons" that are displayed in the
  //                        action status bar (ie: the HTML links in the status bar).
  //
  onUpdateActionButtons: function( stateName, args ) {
    if( this.isCurrentPlayerActive() ) {
      switch( stateName ) {
        case 'setupChoices':
          let color = ( this.gamedatas.setupOption == 1 && ! this.boardChosen ) ? 'gray' : 'blue';
          this.addActionButton( 'button_chooseCastleConfirm', _('Confirm'), 'onChooseCastleConfirm', null, false, color );
          break;
        case 'playerAction':
          //this.addActionButton( 'button_takeWorkers', _('take workers'), 'onTakeWorkers' );
          this.addActionButton( 'button_undoTurn', _('Undo turn'), 'onUndoTurn', null, false, 'red' );
          break;
        case 'client_chooseTakeOrBuy':
          this.addActionButton( 'button_take_tile', _('take it'), 'onChooseToTake' );
          this.addActionButton( 'button_buy_tile', _('buy it'), 'onChooseToBuy' );
          this.addActionButton( 'button_undoTurn', _('Undo turn'), 'onUndoTurn', null, false, 'red' );
          break;
        case 'client_chooseSilvOrWorkers':
          this.addActionButton( 'button_choose_silverlings', this.cob_data.actionText.silv, 'onBuyTileChoice' );
          this.addActionButton( 'button_choose_workers', _('workers'), 'onBuyTileChoice' );
          this.addActionButton( 'button_undoTurn', _('Undo turn'), 'onUndoTurn', null, false, 'red' );
          break;
        case 'client_chooseDiscard':
        case 'client_takeOrBuyPostDiscard':
        case 'client_buyOnlyPostDiscard':
          this.addActionButton( 'button_undoTurn', _('Undo turn'), 'onUndoTurn', null, false, 'red' );
          break;
        case 'advPlaceTile':
          this.addActionButton( 'button_endAction', _('end your action'), 'onEndAction', null, false, 'red' );
          this.addActionButton( 'button_undoTurn', _('Undo turn'), 'onUndoTurn', null, false, 'red' );
          break;
        case 'chooseDepot':
          // TODO remove these blue buttons when click on depots is enough tested
          if ( args.hasKnowledge5 ) {
            for ( let depot=1; depot <=6; depot++ ) {
              let buttonId = 'button_depot_'+depot;
              let buttonString = String(depot);
              this.addActionButton( buttonId, buttonString, 'onChooseDepot' );
              let secondDepot = (depot==6) ? 1 : depot+1;
              buttonId += '_'+secondDepot;
              buttonString += ' + '+secondDepot;
              this.addActionButton( buttonId, buttonString, 'onChooseDepot' );
            }
          }
          this.addActionButton( 'button_undoTurn', _('Undo turn'), 'onUndoTurn', null, false, 'red' );
          break;
        case 'client_choose2ndDepot':
          this.addActionButton( 'button_no2ndDepot', _('No 2nd depot'), 'onNo2ndDepot', null, false, 'red' );
          this.addActionButton( 'button_undoTurn', _('Undo turn'), 'onUndoTurn', null, false, 'red' );
          break;
        case 'chooseGoods':
          this.addActionButton( 'button_chooseGoods', _('OK'), 'onValidateGoodsChoice' );
          this.addActionButton( 'button_undoTurn', _('Undo turn'), 'onUndoTurn', null, false, 'red' );
          break;
        case 'advTakeTile':
          this.addActionButton( 'button_endAction', _('end your action'), 'onEndAction', null, false, 'red' );
          this.addActionButton( 'button_undoTurn', _('Undo turn'), 'onUndoTurn', null, false, 'red' );
          break;
        case 'advSellGoods':
          this.addActionButton( 'button_endAction', _('end your action'), 'onEndAction', null, false, 'red' );
          this.addActionButton( 'button_undoTurn', _('Undo turn'), 'onUndoTurn', null, false, 'red' );
          break;
        case 'castleAdvAction':
          //this.addActionButton( 'button_takeWorkers', _('take workers'), 'onTakeWorkers' );
          this.addActionButton( 'button_undoTurn', _('Undo turn'), 'onUndoTurn', null, false, 'red' );
          break;
        case 'confirmTurn':
          this.addActionButton( 'button_confirmTurn', _('Confirm turn'), 'onConfirmTurn' );
          this.addActionButton( 'button_undoTurn', _('Undo turn'), 'onUndoTurn', null, false, 'red' );
          break;
/*
       Example:
       case 'myGameState':
          // Add 3 action buttons in the action status bar:
          this.addActionButton( 'button_1_id', _('Button 1 label'), 'onMyMethodToCall1' ); 
          this.addActionButton( 'button_2_id', _('Button 2 label'), 'onMyMethodToCall2' ); 
          this.addActionButton( 'button_3_id', _('Button 3 label'), 'onMyMethodToCall3' ); 
          break;
*/
      }
    }
    if ( stateName == 'setupChoices' && ! this.isSpectator ) {
      this.addActionButton( 'button_undoSetupChoices', _('Undo'), 'onUndoSetupChoices' );
    }
  },

  ///////////////////////////////////////////////////
  //// Utility methods

  /*
      Here, you can define some utility methods that you can use everywhere in your javascript
      script.
  */

  getPart: function( word, i ) {
    // Warning: this method can return undefined if arr has less than i+1 keys
    var arr = word.split('_');
    return arr[i];
  },

  onScreenWidthChange: function () {
    // Remove broken "zoom" property added by BGA framework
    this.gameinterface_zoomFactor = 1;
    dojo.style("page-content", "zoom", "");
    dojo.style("page-title", "zoom", "");
    dojo.style("right-side-first-part", "zoom", "");
  },

  onChangeCobPrefMenu: function( evt ) {
    dojo.stopEvent( evt );
    var divIdSplit = evt.currentTarget.id.split('_');
    this.bga.userPreferences.set( divIdSplit[2], divIdSplit[3] );
  },

  setupPreference: function () {
    this.bga.userPreferences.onChange = (prefId, prefValue) => this.onPreferenceChange(prefId, prefValue);
  },

  onPreferenceChange: function (prefId, prefValue) {
    if ( prefId == 101 ) {
      this.playAreaZoom = prefValue / 10;
      $('zoomLevelValue').innerHTML = prefValue;
      this.resizeBoards();
    } else if ( prefId == 104 && prefValue == 1 ) {
      let edClass = this.gamedatas.b1stEdition ? 'cob_1stEd' : 'cob_2019Ed';
      dojo.addClass( dojo.doc.documentElement, edClass );
    }
  },

  /** Override this function to strike out (when loading the page) log messages of moves that have been canceled */
  addMoveToLog: function (logId, moveId) {
    // [Undocumented] Called by BGA framework on new log notification message
    // Handle canceled notifications
    this.inherited(arguments);
    if ( this.gamedatas.canceledMovesIds && this.gamedatas.canceledMovesIds.indexOf(+moveId) != -1 ) {
      dojo.addClass('log_' + logId, 'cob_cancel');
    }
  },

  /** Override this function to inject html for log items  */
  /* @Override */
  format_string_recursive: function(log, args) {
    try {
      if (log && args && !args.processed) {
        args.processed = true;
        // list of variables to replace with html
        var keys = ['dieImage','tileImage','goodsImage','workersImage','silvImage',
                    'silvOrWorkersImage','logIntro'];
        for ( var i in keys ) {
          var key = keys[i];
          if (typeof args[key] == 'string') {
            args[key] = this.getLogImageDiv(key, args);
          }
        }
      }
    } catch (e) {
        console.error(log,args,"Exception thrown", e.stack);
    }
    return this.inherited(arguments);
  },

  getLogImageDiv: function(key, args) {
    var tokenId = args[key];
    var tokenSplit = tokenId.split('_');
    switch ( tokenSplit[0] ) {
      case 'die':
        var coords = this.getDieBgPos( tokenSplit[1], tokenSplit[2] );
        var tokenDiv = this.format_block('jstpl_die_log', { x: coords.x, y: coords.y, value: tokenSplit[1] });
        break;
      case 'tile':
        var bg = this.bgCssValues( tokenSplit[1] );
        var tokenDiv = this.format_block('jstpl_tile_log', { x: bg.x, y: bg.y, name: tokenSplit[2] });
        break;
      case 'goods':
        var tokenDiv = '';
        for ( var i=1; i<tokenSplit.length; i++ ) {
          tokenDiv += ' '+this.format_block('jstpl_goods_log', { type: tokenSplit[i] });
        }
        break;
      case 'workers':
        var oneWorker = this.format_block('jstpl_workers_log', {});
        var nbWorkers = +tokenSplit[1];
        var wkArray = Array(nbWorkers);
        wkArray.fill(oneWorker);
        var tokenDiv = wkArray.join(' ');
        break;
      case 'silverlings':
        var oneSilv = this.format_block('jstpl_silverlings_log', {});
        var nbSilv = +tokenSplit[1];
        var silvArray = Array(nbSilv);
        silvArray.fill(oneSilv);
        var tokenDiv = silvArray.join(' ');
        break;
      default:
        break;
    }
    return tokenDiv;
 },

  /**
   * This method will attach mobile to a new_parent without destroying, unlike original
   * attachToNewParent which destroys mobile and all its connectors (onClick, etc)
   */
  attachToNewParentNoDestroy: function(mobile, new_parent) {
    if (mobile === null) {
        console.error("attachToNewParent: mobile obj is null");
        return;
    }
    if (new_parent === null) {
        console.error("attachToNewParent: new_parent is null");
        return;
    }
    if (typeof mobile == "string") {
        mobile = $(mobile);
    }
    if (typeof new_parent == "string") {
        new_parent = $(new_parent);
    }
    var src = dojo.position(mobile);
    dojo.style(mobile, "position", "absolute");
    dojo.place(mobile, new_parent, "last");
    var tgt = dojo.position(mobile);
    var box = dojo.marginBox(mobile);
    var cbox = dojo.contentBox(mobile);
    var left = box.l + src.x - tgt.x;
    var top = box.t + src.y - tgt.y;
    dojo.style(mobile, {
        left : left + "px",
        top : top + "px"
    });
    box.l += box.w - cbox.w;
    box.t += box.h - cbox.h;
    return box;
  },

  slideToDomNode: function( mobile, newParent, duration, delay ) {
    // We could add an argument to connect function(s) at the end of anim, if needed
    this.attachToNewParentNoDestroy(mobile, newParent);
    var anim = this.slideToObject( mobile, newParent, duration, delay );
    // We want our slided tile to be above other tiles during animation: (this doesn't always work because of stacking context)
    dojo.style( mobile, { zIndex: 5 } );
    dojo.connect(anim, "onEnd", function(mobile) {
        dojo.style( mobile, { top: "", left: "", zIndex: "", position: "" } );// reset inline style so that it does not override other top, left, and z-index settings from our stylesheet
    });
    anim.play();
  },

  ajaxAction: function(action, args, func, err) {
    delete args.action;
    if (typeof func == "undefined" || func == null) {
      func = function(result) {
      };
    }
    var name = this.game_name;
    if (this.checkAction(action)) {
      args.lock = true;
      this.ajaxcall("/" + name + "/" + name + "/" + action + ".html", args,
      this, func, err);
    }
  },

  resetClientStateArgs: function() {
    this.clientStateArgs = {
      tileClickedId: null,
      tileToDiscard: null,
      comingFromConfirmTurn: false,
      depot1: null,
    };
  },

  bgCssValues: function( spritePos ) {
    if ( this.gamedatas.b1stEdition && this.bga.userPreferences.get(104) == 3
      || !this.gamedatas.b1stEdition && this.bga.userPreferences.get(104) == 2 ) {
      // If the art chosen (1st edition or 2019 edition) differs from the edition option (1st ed.
      // rules or 2019 rules), we must use the adapted images in place of the usual ones for the
      // three yellow tiles that have different rules.
      if ( spritePos == 21 ) { spritePos = 70; }
      else if ( spritePos == 30 ) { spritePos = 71; }
      else if ( spritePos == 41 ) { spritePos = 72; }
    }
    // We want values for CSS background-position property, in percentage. This means that we
    // want 0% for the first row or column of our sprites image, and 100% for the last row or
    // column. That's why we divide by 7 for x value, because there are 8 columns in our sprites
    // image (the last one is number 7, since the 1st one is number 0)
    var bgCssValues = { x: Math.round( (spritePos % 8) * 1000 / 7 ) / 10, // Rounded to 1 decimal
                  y: Math.round( Math.floor(spritePos / 8) * 1000 / (this.numRowsInTileSprites-1) ) / 10 };
    return bgCssValues;
  },

  setDieBgPos: function( dieDivId, dieSide, plColor ) {
    var coords = this.getDieBgPos( dieSide, plColor );
    dojo.style( dieDivId, 'backgroundPosition', coords.x+'% '+coords.y+'%' );
    // We don't use background-position-x and -y because it's not supported by Opera Mini, unfortunately.
  },

  getDieBgPos: function( dieSide, plColor ) {
    var x = (dieSide-1) * 20;
    if ( plColor == "ff0000" ) var y = 0;
    else if ( plColor == "008000" ) var y = 25;
    else if ( plColor == "0000ff" ) var y = 50;
    else if ( plColor == "000000" ) var y = 75;
    else if ( plColor == "ffffff" ) var y = 100;
    return { x: x, y: y };
  },

  placePlBoardItem: function( type, plId ) {
    dojo.place( this.format_block( 'jstpl_plPanelItem', {
                    type: type,
                    plId: plId,
                } ), 'player_board_'+plId, 'last' );
  },

  getTileDestDivId: function( tile ) {
    switch ( tile.location ) {
      case "estate":
        return "space_"+tile.player_id+"_estate_"+tile.location_arg;
      case "storage":
        return "space_"+tile.player_id+"_storage_"+tile.location_arg;
      case "mainboard":
        return 'space_mainboard_'+tile.location_arg;
      case "discardPl":
        return 'discarded_tiles';
      case "discard":
        return 'discarded_phase'+tile.location_arg;
    }
  },

  getGoodsDivAndZone: function( goods ) {
    switch ( goods.location ) {
      case "storage":
        return { 'divId': 'cob_player_board_'+goods.player_id,
                  'zone': this.goodsPlStorage[goods.player_id][goods.location_arg] };
      case "main_round":
        return { 'divId': 'goods_round_'+goods.location_arg,
                  'zone': null };
      case "main_depot":
        return { 'divId': 'main_board',
                  'zone': this.goodsMainDepots[goods.location_arg][goods.zone_nb] };
      case "sold":
        return { 'zone': null };
    }
  },

  placeGoods: function( goodsToPlace ) {
    var inZone = true;
    switch ( goodsToPlace.location ) {
      case "storage":
        var destDivId = 'cob_player_board_'+goodsToPlace.player_id;
        var destZone = this.goodsPlStorage[goodsToPlace.player_id][goodsToPlace.location_arg];
        break;
      case "main_round":
        var destDivId = 'goods_round_'+goodsToPlace.location_arg;
        var inZone = false;
        break;
      case "main_depot":
        var destDivId = 'main_board';
        var destZone = this.goodsMainDepots[goodsToPlace.location_arg][goodsToPlace.zone_nb];
        break;
      case "sold":
        var destDivId = 'goods_sold_'+goodsToPlace.player_id;
        var inZone = false;
        break;
    }
    // Can't remember why I stopped using getGoodsDivAndZone() here, but there was certainly a reason.
    // var dest = this.getGoodsDivAndZone( goodsToPlace );
    dojo.place( this.format_block( 'jstpl_goods', 
                                   { id: goodsToPlace.id, type: goodsToPlace.type } ),
                destDivId ); // dest.divId
    if ( inZone ) { // dest.zone
      destZone.placeInZone( 'goods_'+goodsToPlace.id );// dest.zone.placeInZone
    }
    if ( goodsToPlace.location === 'storage' && goodsToPlace.player_id == this.player_id ) {
      this.connect( $('goods_'+goodsToPlace.id), 'onclick', 'onSellGoods' );
    }
  },

  placeTile: function( tileToPlace ) {
    if ( tileToPlace.location == 'discard' && ['1','2','3','4'].indexOf(tileToPlace.location_arg) == -1 ) {
      return;
    }
    var bgCssValues = this.bgCssValues( tileToPlace.sprite_pos );
    dojo.place( this.format_block( 'jstpl_tile',
                                   { id: tileToPlace.id, x: bgCssValues.x, y: bgCssValues.y } ),
                this.getTileDestDivId( tileToPlace ) );
    if ( ! this.isSpectator ) {
      this.connect( $('tile_clickzone_'+tileToPlace.id), 'onclick', 'onClickTile' );
    }
    // Tooltip:
    var html = this.getTooltipHtml( tileToPlace.sprite_pos );
    this.addTooltipHtml( 'tile_clickzone_'+tileToPlace.id, html, 300 );
  },

  placeNoTooltipHelpTile: function( spritePos, destDivId, action ) {
    let bgCssValues = this.bgCssValues( spritePos, destDivId );
    dojo.place( this.format_block( 'jstpl_tile_noTooltipSelector',
                                    {
                                      spritePos: spritePos,
                                      x: bgCssValues.x,
                                      y: bgCssValues.y,
                                    } ),
                destDivId );
    dojo.connect( $( 'tile_noTooltip_'+spritePos ), 'onclick', this, action );
  },

  getTooltipHtml: function( spritePos ) {
    if ( this.gamedatas.b1stEdition && 'descr1stEd' in this.cob_data.ttText.tiles[spritePos] ) {
      var tTipDescr = this.cob_data.ttText.tiles[spritePos].descr1stEd;
    }
    else {
      var tTipDescr = this.cob_data.ttText.tiles[spritePos].descr;
    }
    var bgCssValues = this.bgCssValues( spritePos );
    var html = this.format_block( 'jstpl_tileTtip', {
      x: bgCssValues.x, y: bgCssValues.y,
      tileName: this.cob_data.ttText.tiles[spritePos].name,
      tTipDescr: tTipDescr,
    });
    return html;
  },

  showHideAdditionalSection: function( evt ) {
    dojo.stopEvent( evt );
    let titleDiv = evt.currentTarget.id;
    let sectionDiv = titleDiv.slice( 0, -6 ); // remove '_title' at the end of the id string
    if ( dojo.hasClass( sectionDiv, 'cob_visible' ) ) {
      dojo.replaceClass( titleDiv, 'cob_closed', 'cob_open' );
      dojo.removeClass( sectionDiv, 'cob_visible' );
    }
    else {
      dojo.replaceClass( titleDiv, 'cob_open', 'cob_closed' );
      dojo.addClass( sectionDiv, 'cob_visible' );
    }
  },

  showPlPanelSettings: function( evt ) {
    dojo.stopEvent( evt );
    this.plPanelSettings.show();
  },

  showTileHelp: function( evt ) {
    dojo.stopEvent( evt );
    var spritePos = this.getPart( evt.currentTarget.id, 2 );
    if ( spritePos < 16 || spritePos > 41 ) {
      dojo.style( 'help_noTooltip_selector_yellowTiles', 'display', 'none' );
    }
    $('help_noTooltip_text').innerHTML = this.getTooltipHtml( spritePos );
  },

  showYellowTiles: function( evt ) {
    dojo.stopEvent( evt );
    dojo.empty( 'help_noTooltip_text' );
    dojo.style( 'help_noTooltip_selector_yellowTiles', 'display', 'block' );
  },

  placeEstSpBg: function( plId, plEstateSpaces, boardChoice=false ) {
    // This method can be used to place estate background for real player boards (in this case
    // boardChoice parameter is not passed), but also to display two boards to choose among at
    // the beginning of a game in classical setup option.
    if ( boardChoice ) {
      var bSetPossibleCastles = false;
      var destDivId = 'avBoard_'+boardChoice;
      var idPref = 'bc'+boardChoice+'_';
    }
    else {
      var bSetPossibleCastles = this.gamedatas.gamestate.name == 'setupChoices'
                            && plId == this.player_id && this.isCurrentPlayerActive();
      var destDivId = 'estBg_'+plId;
      var idPref = '';
    }
    for ( var spaceId in plEstateSpaces ) {
      var estSp = plEstateSpaces[spaceId];
      var estSpCoords = this.gamedatas.estSpCoords[spaceId];
      dojo.place( this.format_block( 'jstpl_estSpaceBg',
                                     { plId: plId, 
                                       spaceId: idPref+spaceId,
                                     spaceType: estSp['type'],
                                     left: estSpCoords.left,
                                     top: estSpCoords.top } ),
                  destDivId );
      dojo.place( this.format_block( 'jstpl_estSpaceBg_die',
                                     { dieNb: estSp['dieValue'] } ),
                  'estSpaceBg_'+plId+'_'+idPref+spaceId );
      if ( bSetPossibleCastles && estSp['type'] == 'castle' ) {
        dojo.addClass( 'space_'+plId+'_estate_'+spaceId, 'cob_possible' );
      }
    }
  },

  placeAvBoardsSpBg: function() {
    var pl = this.gamedatas.players[this.player_id];
    this.placeEstSpBg( pl.id, pl.bc1_estSp, '1' );
    this.placeEstSpBg( pl.id, pl.bc2_estSp, '2' );
    dojo.query( '.estSpaceBg' ).style( {
                    width: (this.tileWidth*this.playAreaZoom) + 'px',
                    height: (this.tileHeight*this.playAreaZoom) + 'px',
    });
  },

  placePossMoveItems: function( wkNeeded, destDivId ) {
    if ( wkNeeded === 0 ) {
      dojo.place( this.format_block( 'jstpl_possMoveItem', {type:'grCheck'} ), destDivId );
    }
    else {
      for ( let i=0; i<wkNeeded; i++ ) {
        dojo.place( this.format_block( 'jstpl_possMoveItem', {type:'workers'} ), destDivId );
      }
    }
  },

  addSelectableTilesInStorage: function( possibleTiles ) {
    for ( let tileId in possibleTiles ) {
      let possibleSpaces = possibleTiles[tileId];
      if ( possibleSpaces.length == 0 ) {
        dojo.place( this.format_block( 'jstpl_possMoveItem', {type:'redCross'} ), 'possMove_wrap_tile_'+tileId );
      }
      else {
        dojo.addClass( 'tile_'+tileId, 'cob_possible' );
        dojo.place( this.format_block( 'jstpl_possMoveItem', {type:'quMark'} ), 'possMove_wrap_tile_'+tileId );
      }
    }
  },

  addPossibleSellGoods: function( storage ) {
    let goodsPMBorderDivId = 'goods_possMoveBorder_'+this.player_id+'_'+storage;
    let nbGoods = dojo.query( '.goods_real', 'goods_storage_'+this.player_id+'_'+storage ).length;
    let size = 110 + (nbGoods-1) * 10;
    let top = 12.5+ (nbGoods-1) * 10;
    dojo.setStyle( goodsPMBorderDivId, { width: size+'%', height: size+'%', top: '-'+top+'%' } );
    dojo.addClass( goodsPMBorderDivId, 'cob_possible' );
  },

  highlightBuyableTiles: function() {
    var buyableClass = ( this.hasKnowledge6 ) ? '.tile' : '.black .tile';
    dojo.query( buyableClass, 'mb_spaces_depots_ctnr' ).addClass( 'cob_possible' );
  },

  cancelDieSelectedEffects: function() {
    // This method's name can be a bit misleading: it's also useful at the end of an advantage
    // state (so no die implied) to remove highlighting of tiles that can be taken / placed.
    var plBdDivId = 'cob_player_board_'+this.player_id;
    dojo.query( '.die_real', plBdDivId ).removeClass( 'cob_selected' );
    dojo.query( '.possMove_wrap', plBdDivId ).empty();
    dojo.query( '.possMove_wrap', 'mb_spaces_depots_ctnr' ).empty();
    dojo.query( '.tile_real, .goods_possMoveBorder, .takeWorkers_button', plBdDivId ).removeClass( 'cob_possible' );
    dojo.query( '.numbered .tile_real', 'mb_spaces_depots_ctnr' ).removeClass( 'cob_possible' );
    dojo.query( '.goods_possMoveBorder', plBdDivId ).style( { width: '', height: '', top: '' } );
    this.selectedDie = 0;
  },

  cancelSelectedTileToPlace: function() {
    this.selectedTile = null;
    // A tile selected for discard has also cob_selected class, we don't want to remove it
    if ( this.clientStateArgs.tileToDiscard === null ) {
      dojo.query( '.tile', 'cob_player_board_'+this.player_id ).removeClass( 'cob_selected' );
    }
    dojo.query( '.cob_space', 'estSpaces_'+this.player_id ).removeClass( 'cob_possible' );
    dojo.query( '.possMove_wrap', 'estSpaces_'+this.player_id ).empty();
  },

  dieUsed: function( plId, dieNb ) {
    var dieDivId = 'die_'+plId+'_'+dieNb;
    if ( plId == this.player_id ) {
      dojo.removeClass( dieDivId, 'cob_selected' );
      this.selectedDie = 0;
    }
    dojo.replaceClass( dieDivId, 'cob_used', 'cob_available' );
  },

  checkPossibleToBuy: function() {
    var bPossibleToBuy = (this.tileBoughtThisTurn === '0') &&
        ( this.nbSilverlings > 1 || 
          // New edition rule: possible to buy with workers if hasKnowledge6
          ( ! this.gamedatas.b1stEdition && this.hasKnowledge6 && this.nbWorkers > 1 ) );
    return bPossibleToBuy;
  },

  updateWorkers: function( plId, nbWorkers ) {
    $( 'counter_workers_plPanel_'+plId ).innerHTML = nbWorkers;
    $( 'counter_workers_plBoard_'+plId ).innerHTML = nbWorkers;
    if ( plId == this.player_id ) {
      this.nbWorkers = nbWorkers;
    }
  },

  updateSilverlings: function( plId, nbSilv ) {
    $( 'counter_silverlings_plPanel_'+plId ).innerHTML = nbSilv;
    $( 'counter_silverlings_plBoard_'+plId ).innerHTML = nbSilv;
    if ( plId == this.player_id ) {
      this.nbSilverlings = nbSilv;
    }
  },

  updateSoldGoods: function( plId, soldGoods ) {
    var totalSoldGoods = 0;
    // Tooltip
    if ( plId == this.player_id ) {
      var tooltipHtml = this.buildHtmlSoldGoods( plId, soldGoods, 'TT' );
      this.addTooltipHtml( 'goods_sold_'+plId, tooltipHtml, 600 );
      this.addTooltipHtml( 'goods_sold_number_'+plId, tooltipHtml, 600 );
      this.htmlSoldGoodsTt = this.buildHtmlSoldGoods( plId, soldGoods, 'Dlg' );
    }
    for ( var i in soldGoods ) {
      totalSoldGoods += soldGoods[i];
    }
    $( 'goods_sold_number_'+plId ).innerHTML = totalSoldGoods;
  },

  buildHtmlSoldGoods: function( plId, soldGoods, ttOrDlg ) {
    var tooltipHtml = '<div id="soldGoods'+ttOrDlg+'_ctnr_'+plId+'" class="soldGoodsTT_ctnr">';
    for ( var i in soldGoods ) {
      tooltipHtml += '<div class="goods soldGoodsTT type_'+i+'">';
      tooltipHtml += '<div class="goods_sold_number_TT">'+soldGoods[i]+'</div>';
      tooltipHtml += '</div>';
    }
    tooltipHtml += '</div>';
    return tooltipHtml;
  },

  showSoldGoods: function( evt ) {
    dojo.stopEvent( evt );
    // For players who can't display tooltips
    // We create it each time, we don't use undocumented bCloseIsHiding because it doesn't work in
    // archive mode (standard_popin are destroyed on each notif by sendNextArchive())
    this.mySoldGoods.create( 'mySoldGoods' );
    this.mySoldGoods.setTitle( _("sold goods") );
    this.mySoldGoods.setContent( this.htmlSoldGoodsTt );
    this.mySoldGoods.show();
  },

  buildFinalScoringTable: function( scoreTable ) {
    var html = '';
    for ( var rowKey in scoreTable ) {
      var row = scoreTable[rowKey];
      html+='<tr>';
      for ( var colId in row ) {
        var cell = row[colId];
        if ( rowKey == 'header' && colId != 0 ) {
          // We don't use BGA built-in methods to colorize player names, because they don't
          // work (or at least I don't know how) when reloading a game to see final situation.
          cell = '<span style="color:#'+this.gamedatas.players[colId].color+';">'+cell+'</span>';
        }
        if ( colId == 0 && rowKey != 'header' ) { cell = _(cell); }
        html+= (rowKey=='header') ? '<th>'+cell+'</th>' : '<td>'+cell+'</td>';
      }
      html+='</tr>';
    }
    $('finalScoringTable').innerHTML = html;
  },

  moveUpPlBoard: function( evt ) {
    dojo.stopEvent( evt );
    var plId = this.getPart( evt.currentTarget.id, 3 );
    dojo.place( 'player_block_'+plId, 'main_board', 'after' );
  },

  switchMbHelp: function( evt ) {
    dojo.stopEvent( evt );
    if ( this.getPart( evt.currentTarget.id, 3 ) == 'next' ) {
      this.mbHelpCurrent = (this.mbHelpCurrent<this.mbHelpMax) ? this.mbHelpCurrent+1 : 0;
    }
    else { // 'prev'
      this.mbHelpCurrent = (this.mbHelpCurrent>0) ? this.mbHelpCurrent-1 : this.mbHelpMax;
    }
    var posX = 100 * this.mbHelpCurrent / this.mbHelpMax;
    dojo.style( 'help_mboard', 'backgroundPosition', posX+'% 0%' );
    dojo.query( '.help_mboard_slide' ).removeClass( 'cob_visible' );
    dojo.addClass( 'help_mboard_slide_'+this.mbHelpCurrent, 'cob_visible' );
  },

  onClickZoomLevel: function( evt ) {
    dojo.stopEvent( evt );
    var upOrDown = this.getPart( evt.currentTarget.id, 2 );
    if ( upOrDown == 'up' ) {
      var zoomLevel = this.bga.userPreferences.get(101) + 1;
      if ( zoomLevel > 20 ) {
        return;
      }
    }
    else if ( upOrDown == 'down' ) {
      var zoomLevel = this.bga.userPreferences.get(101) - 1;
      if ( zoomLevel < 6 ) {
        return;
      }
    }
    else {
      return;
    }
    this.bga.userPreferences.set( 101, zoomLevel );
  },

  resizeBoards: function() {
    // Most elements are sized using percentages relative to main_board or player_board, but some
    // are fixed for various reasons, so we must resize them here when players zoom in or out.
    // If elements that are resized by resizeBoards() are placed AFTER setup(), we must resize
    // them when placed, otherwise they won't have a correct size (e.g. .estSpaceBg and starting
    // castles, that are placed just before first phase, in notif_startingBoardsAndCastles(),
    // after setupChoices gamestate, and new tiles and goods at the beginning of each phase,
    // in notif_newPhase()).
    var zoom = this.playAreaZoom;
    this.default_viewport = "width=" + 600*zoom;
    //this.adaptPlayersPanels();
    this.onScreenWidthChange();
    dojo.setStyle( 'main_board', {
                              width: (this.mainBoardWidth*zoom) + 'px',
                              height: (this.mainBoardHeight*zoom) + 'px',
    } );
    dojo.query( '.cob_player_board' ).style( {
                              width: (this.plBoardWidth*zoom) + 'px',
                              height: (this.plBoardHeight*zoom) + 'px',
    } );
    dojo.query( '.avBoard' ).style( {
                              width: (this.availableBoardWidth*zoom) + 'px',
                              height: (this.availableBoardHeight*zoom) + 'px',
    } );
    dojo.query( '.goods_real' ).style( {
                              width: (this.goodsSize*zoom) + 'px',
                              height: (this.goodsSize*zoom) + 'px',
    } );
    dojo.query( '.cob_space, .estSpaceBg, .mbSpaceBg, #help_noTooltip_selector .tile, .tile_real' ).style( {
                              width: (this.tileWidth*zoom) + 'px',
                              height: (this.tileHeight*zoom) + 'px',
    } );
    dojo.query( '.cob_disc' ).style( {
                              width: (this.discSize*zoom) + 'px',
                              height: (this.discSize*zoom) + 'px',
    } );
    dojo.setStyle( 'ship_order_ctnr', 'fontSize', this.orderFontSize*zoom + 'px' );
    dojo.setStyle( 'help_mboard_title', 'fontSize', this.helpFontSize*zoom + 'px' );
    if ( ! this.isSpectator ) {
      dojo.setStyle( 'discardButton', 'fontSize', this.buttonFontSize*zoom + 'px' );
    }
    dojo.query( '.help_mboard_slide_colorblind .help_mboard_item' ).style( 'fontSize', this.helpColorblindFontSize*zoom + 'px' );
    dojo.query( '.goods_sold_number' ).style( 'fontSize', this.soldGoodsNumberFontSize*zoom + 'px' );
    dojo.query( '.plBoardCounters' ).style( 'fontSize', this.plBoardCountersFontSize*zoom + 'px' );
    dojo.query( '.plBdNumber' ).style( 'fontSize', this.plBoardNumberFontSize*zoom + 'px' );
    // Borders thickness (must be an integer, percentage values don't work)
    let border3Width = Math.round( 3 * zoom );
    let border2Width = Math.round( 2 * zoom );
    dojo.setAttr( 'ebd-body', 'data-border3Width', border3Width );
    dojo.setAttr( 'ebd-body', 'data-border2Width', border2Width );
    if ( ! this.isSpectator ) {
      let padding6 = Math.round( 6 * zoom );
      dojo.setAttr( 'discardButton', 'padding', padding6 );
    }
    
    // Modify item_width and item_height for all discs and goods Zones
    for ( var i in this.orderTrackZones ) {
      var zone = this.orderTrackZones[i];
      zone.item_width = zone.item_height = this.discSize*zoom;
      zone.updateDisplay();
    }
    for ( var dep in this.goodsMainDepots ) {
      for ( var nb in this.goodsMainDepots[dep] ) {
        var zone = this.goodsMainDepots[dep][nb];
        zone.item_width = zone.item_height = this.goodsSize*zoom;
        zone.item_margin = 4*zoom;
        zone.updateDisplay();
      }
    }
    for ( var plId in this.goodsPlStorage ) {
      for ( var nb in this.goodsPlStorage[plId] ) {
        var zone = this.goodsPlStorage[plId][nb];
        zone.item_width = zone.item_height = this.goodsSize*zoom;
        zone.item_margin = 4*zoom;
        zone.updateDisplay();
      }
    }
  },

  ///////////////////////////////////////////////////
  //// Player's action

  onChooseBoard: function( evt ) {
    dojo.stopEvent( evt );
    var bdChoice = this.getPart( evt.currentTarget.id, 1 );
    var boardNb = this.gamedatas.players[this.player_id]['board_choice_'+bdChoice];
    this.ajaxAction( "chooseBoard", { boardNb: boardNb } );      
  },

  onChooseCastleConfirm: function( evt ) {
    dojo.stopEvent( evt );
    // Castle has been selected in onAddTileToEstate()
    var queryItems = dojo.query( '.cob_space.cob_selected');
    
    if( ! this.boardChosen ){
      this.showMessage( _("You must choose a board first"), 'error' );
      return;
    }
    if(queryItems.length != 1){
      this.showMessage( _("You must select exactly 1 location"), 'error' );
      return;
    }

    //space_{player_id}_estate_{space}
    var estateId = this.getPart( queryItems[0].id, 3 );
    this.ajaxAction( "chooseStartingCastle", { estateId:estateId } );      
  },

  onUndoSetupChoices: function( evt ) {
    dojo.stopEvent( evt );
    this.checkPossibleActions( 'undoSetupChoices' );
    this.ajaxcall( '/'+this.game_name+'/'+this.game_name+'/undoSetupChoices.html', { lock: true }, this, function( result ) {} ); // No ajaxAction() here because it uses checkAction(), which we don't want since current player is not active.
  },

  onChooseDie: function( evt ) {
    dojo.stopEvent( evt );
    if ( this.isInterfaceLocked() ) {
      return;
    }
    // If we ever use playerAction state for using an advantage, we must prevent players from selecting a die when advantage
    var dieDivId = evt.currentTarget.id;
    var gamestate = this.gamedatas.gamestate;
    var states = ['playerAction','client_takeOrBuyPostDiscard']; // We don't allow (un)selecting dice during
                              // client_chooseDiscard on purpose (not useful), so that we don't need to define
                              // descriptionmyturnDefault/dieChosen/WhithoutBuy for this state.
    if ( ! this.isCurrentPlayerActive()
          || states.indexOf( gamestate.name ) == -1
          || dojo.hasClass(dieDivId, 'cob_used') ) {
      return;
    }
    this.cancelSelectedTileToPlace();
    if ( dojo.hasClass( dieDivId, 'cob_selected' ) ) {
      this.cancelDieSelectedEffects();
      if ( this.checkPossibleToBuy() ) {
        this.highlightBuyableTiles();
        //dojo.query( '.black .tile', 'mb_spaces_depots_ctnr' ).addClass( 'cob_possible' );
        this.gamedatas.gamestate.descriptionmyturn = gamestate.descriptionmyturnDefault;
      }
      else {
        this.gamedatas.gamestate.descriptionmyturn = gamestate.descriptionmyturnWithoutBuy;
      }
      this.updatePageTitle();
    }
    else {
      let dieNb = +this.getPart( dieDivId, 2 );
      let possibleMovesDie = gamestate.args.possibleMoves[dieNb];
      if ( this.selectedDie !== 0 ) {
        this.cancelDieSelectedEffects();
      }
      this.selectedDie = dieNb;
      dojo.addClass( dieDivId, 'cob_selected' );
      //Remove buyable tiles highlighting, because it's not possible to buy when a die is selected.
      dojo.query( '.tile', 'mb_spaces_depots_ctnr' ).removeClass( 'cob_possible' );
      // possible moves for Take tile action
      for ( let tileId in possibleMovesDie.takeTile.tiles ) {
        dojo.addClass( 'tile_'+tileId, 'cob_possible' );
      }
      for ( let depot in possibleMovesDie.takeTile.depots ) {
        this.placePossMoveItems( possibleMovesDie.takeTile.depots[depot], 'possMove_wrap_depot_'+depot );
      }
      if ( gamestate.name == 'playerAction' ) {
        dojo.addClass( 'takeWorkers_button_'+this.player_id, 'cob_possible' );
        // possible moves for Place tile action
        this.addSelectableTilesInStorage( possibleMovesDie.placeTile );
        // possible moves for Sell goods action
        for ( let storage in possibleMovesDie.sellGoods ) {
          let wkNeeded = possibleMovesDie.sellGoods[storage];
          let goodsPMItemsWrapDivId = 'possMove_wrap_gdsStorage_'+this.player_id+'_'+storage;
          this.addPossibleSellGoods( storage );
          this.placePossMoveItems( wkNeeded, goodsPMItemsWrapDivId );
        }
      }
      this.gamedatas.gamestate.descriptionmyturn = gamestate.descriptionmyturnDieChosen;
      this.updatePageTitle();
    }
  },

  onDiscardTile: function( evt ) {
    dojo.stopEvent( evt );
    if ( this.gamedatas.gamestate.name == 'confirmTurn' ) {
      this.clientStateArgs.comingFromConfirmTurn = true;
    }
    else if ( this.gamedatas.gamestate.name != 'playerAction' ) {
      // Should not happen, but just in case of a bug causing discard button to be visible when impossible to discard
      this.showMessage( "Bug: discard button visible when impossible to discard", "error" );
      return;
    }
    dojo.style( 'discardButton', 'visibility', '' );
    this.setClientState( "client_chooseDiscard", {
                    descriptionmyturn: _("Choose a tile to discard"),
                    possibleactions: [ 'chooseDiscard', 'undoTurn' ],
    });
  },

  onClickTile: function( evt ) {
    dojo.stopEvent( evt );
    var parentDiv = evt.currentTarget.parentElement.parentElement.id;
    var parentDiv2 = this.getPart( parentDiv, 2 );
    if ( this.getPart( parentDiv, 0 ) == 'discarded' || parentDiv2 == 'estate' ) {
      return;
    }
    if ( parentDiv2 == 'storage' ) {
      if ( this.getPart( parentDiv, 1 ) == this.player_id ) {
        if ( this.gamedatas.gamestate.name == 'client_chooseDiscard' ) {
          if ( ! this.checkAction( 'chooseDiscard' ) ) { return; }
          this.clientStateArgs.tileToDiscard = this.getPart( evt.currentTarget.id, 2 );
          dojo.addClass( evt.currentTarget.parentElement.id, 'cob_selected' );
          // If coming from confirmTurn state, go to a specific limited client state (buy only), else to client_takeOrBuyPostDiscard
          if ( this.clientStateArgs.comingFromConfirmTurn ) {
            this.setClientState( "client_buyOnlyPostDiscard", this.cob_data.actionText.clStatePostDiscardEndTurn );
            return;
          }
          this.setClientState( "client_takeOrBuyPostDiscard", this.cob_data.actionText.clStatePostDiscard );
        }
        else {
          this.onChooseTileToPlace( evt );
        }
      }
    }
    else if ( this.getPart( parentDiv, 1 ) == 'mainboard' ) {
      this.onTakeFromMainBoard( evt );
    }
    else {
      this.showMessage( "Bug: tile placement detection failed", "error" );
    }
  },

  onTakeFromMainBoard: function( evt ) {
    var stateName = this.gamedatas.gamestate.name;
    if ( ( ! this.checkAction( 'takeTile', true ) && ! this.checkAction( 'buyTile', true ) )
          || stateName == 'client_chooseSilvOrWorkers'
          || stateName == 'client_chooseTakeOrBuy' ) {
      this.showMoveUnauthorized();
      return;
    }
    if ( stateName == 'advPlaceTile' && this.gamedatas.b1stEdition ) {
      this.showMessage( _("You can't buy during an action in 1st edition."), "error" );
      return;
    }
    this.cancelSelectedTileToPlace(); // Is it necessary to do this now? Because if we exit with an error message (eg impossible to buy, unselect die), cob_selected class is removed. Maybe not a big deal anyway.
    if ( this.gamedatas.gamestate.args !== null
        && this.gamedatas.gamestate.args.discardPossible
        && this.clientStateArgs.tileToDiscard === null ) {
      this.showMessage( _("You have three tiles in storage, you must discard first"), "error" );
      return;
    }
    var tileId = this.getPart( evt.currentTarget.id, 2 );
    var bTileFromBlackDepot = ( this.getPart(evt.currentTarget.parentElement.parentElement.id, 2) > 23 );

    if ( this.selectedDie !== 0 ) {
      if ( bTileFromBlackDepot ) { 
        this.showMessage( this.cob_data.actionText.notFromCentralDepot+" "+this.cob_data.actionText.unselectDie, 'error' );
        return;
      }
      var actionArgs = { dieChosen: this.selectedDie, tileId: tileId };
      if ( this.clientStateArgs.tileToDiscard !== null ) {
        actionArgs.discardedTile = this.clientStateArgs.tileToDiscard;
      }
      this.ajaxAction( 'takeTile', actionArgs );
      return;
    }

    // Now we're sure that no die is selected. We'll first deal with a special case:
    if ( stateName == 'castleAdvAction' && ! this.gamedatas.b1stEdition ) {
      // Does player want to take this tile or to buy it?
      if ( bTileFromBlackDepot ) {
        // Tile from central depot, so it can't be taken with castle advantage anyway.
        if ( this.buyPossible( tileId, false ) ) {
          // If buyPossible() sent us to client_chooseSilvOrWorkers, we mustn't trigger an ajax
          // call now
          if ( this.gamedatas.gamestate.name !== 'client_chooseSilvOrWorkers' ) {
            this.ajaxAction( 'buyTile', { tileId: tileId, silvOrWorkers: 'silverlings' } );
            return;
          }
        }
        // We must return, because tile from black depot but impossible to buy (an error message
        // has been shown by buyPossible()), or we went to chooseSilvOrWorkers client state.
        return;
      }
      else if ( this.hasKnowledge6 ) {
        // Special case of the special case: regarding tile and gamestate, it's possible to buy
        // this tile or to take it with castle advantage. Let's check if it's possible regarding
        // player related datas.
        if ( this.buyPossible( tileId, true ) ) {
          this.clientStateArgs.tileClickedId = tileId;
          this.setClientState("client_chooseTakeOrBuy", {
            descriptionmyturn : _("Buy this tile or take it with the castle advantage?"),
            possibleactions: [ 'takeTile', 'undoTurn' ],
          });
          return;
        }
        // If this tile can't be bought, we continue and it will be taken (castle advantage)
      }
    }
    // And now we continue to determine what this onClickTile() will trigger depending on the
    // gamestate we're in
    if ( stateName == 'advTakeTile' || stateName == 'castleAdvAction' ) {
      // Tile taken with an advantage, but possible only in numbered depots
      if ( bTileFromBlackDepot ) {
        // Can't take this tile, and the only possibility to buy this tile has already been dealt
        // with in a previous if block (castle adv. & 2019 ed.)
        this.showMessage( this.cob_data.actionText.notFromCentralDepot, "error" );
        return;
      }
      this.ajaxAction( 'takeTile', { dieChosen: 0, tileId: tileId } );
    }
    else {
      // We're in one of the following gamestates: playerAction (with no selected die),
      // client_takeOrBuyPostDiscard, confirmTurn, or chooseTileToPlace (city hall advantage
      // only) and 2019 edition (so it's possible to buy a tile before using the free place tile).
      if ( bTileFromBlackDepot || this.hasKnowledge6 ) {
        if ( this.buyPossible( tileId, false ) ) {
          // If buyPossible() sent us to client_chooseSilvOrWorkers, we mustn't trigger an ajax
          // call now, and we must return;
          if ( this.gamedatas.gamestate.name !== 'client_chooseSilvOrWorkers' ) {
            var actionArgs = { tileId: tileId, silvOrWorkers: 'silverlings' };
            if ( this.clientStateArgs.tileToDiscard !== null ) {
              actionArgs.discardedTile = this.clientStateArgs.tileToDiscard;
            }
            this.ajaxAction( 'buyTile', actionArgs );
          }
        }
        return; // return in any case if black depot or knowledge 6, because buyPossible() has
                // already shown error messages
      }
      // This tile can't be bought
      if ( stateName == 'confirmTurn' ) {
        this.showMessage( _("You have performed your two actions, you must confirm or undo your turn (or buy a tile if possible)"), "error" );
      }
      else if ( stateName == 'playerAction' || stateName == 'client_takeOrBuyPostDiscard' ) {
        this.showMessage( _("You must select a die first"), "error" );
      }
      // No message if in chooseTileToPlace? Should be obvious. (or maybe "you can't buy a tile from a numbered depot"?)
    }
  },

  buyPossible: function( tileId, bTakePossible ) {
    // If bTakePossible is true, it means that me must only check if buying is possible, without
    // showing error messages nor going now to client_chooseSilvOrWorkers
    if ( this.tileBoughtThisTurn !== "0" ) {
      if ( ! bTakePossible ) {
        this.showMessage( _("You have already bought a tile this turn"), "error" );
      }
      return false;
    }
    if ( this.hasKnowledge6 && ! this.gamedatas.b1stEdition ) {
      // Player can choose to use workers instead of silverlings
      if ( this.nbSilverlings < 2 && this.nbWorkers < 2 ) {
        if ( ! bTakePossible ) {
          this.showMessage( this.cob_data.actionText.notEnoughSilvOrWorkers, "error" );
        }
        return false;
      }
      // If only one choice, go to client_chooseSilvOrWorkers anyway, or ask to confirm the only valid choice?
      // Let player choose (client state or dialog window?)
      if ( ! bTakePossible ) {
        this.clientStateArgs.tileClickedId = tileId;
        this.setClientState("client_chooseSilvOrWorkers", {
          descriptionmyturn: this.cob_data.actionText.chooseSilvOrWorkers,
          possibleactions: [ 'buyTile', 'undoTurn' ],
        });
      }
      return true; // When returning to launching method, we must not throw an ajax call or
                    // continue in case of client state!
    }
    else {
      // First edition or no knowledge tile 6: normal buy rules
      if ( this.nbSilverlings < 2 ) {
        if ( ! bTakePossible ) {
          this.showMessage( this.cob_data.actionText.notEnoughSilv, "error" );
        }
        return false;
      }
      return true;
    }
  },

  onChooseToBuy: function( evt ) {
    dojo.stopEvent( evt );
    // We're in client_chooseTakeOrBuy, so we know that we have knowledge tile 6, that we are
    // in 2019 edition and that we can buy this tile.
    this.setClientState("client_chooseSilvOrWorkers", {
        descriptionmyturn: this.cob_data.actionText.chooseSilvOrWorkers,
        possibleactions: [ 'buyTile', 'undoTurn' ],
    });
  },

  onChooseToTake: function( evt ) {
    dojo.stopEvent( evt );
    this.ajaxAction( 'takeTile', { dieChosen: 0, tileId: this.clientStateArgs.tileClickedId } );
  },

  onBuyTileChoice: function( evt ) {
    dojo.stopEvent( evt );
    var choice = this.getPart( evt.currentTarget.id, 2 );
    if ( choice == 'silverlings' && this.nbSilverlings < 2 ) {
      this.showMessage( this.cob_data.actionText.notEnoughSilv, "error" );
      return;
    }
    if ( choice == 'workers' && this.nbWorkers < 2 ) {
      this.showMessage( _("You don't have enough workers"), "error" );
      return;
    }
    var actionArgs = { tileId: this.clientStateArgs.tileClickedId, silvOrWorkers: choice };
    if ( this.clientStateArgs.tileToDiscard !== null ) {
      actionArgs.discardedTile = this.clientStateArgs.tileToDiscard;
    }
    this.ajaxAction( 'buyTile', actionArgs );
  },

  onChooseTileToPlace: function( evt ) {
    if ( ! this.checkAction('placeTile') ) { return; }
    var gamestate = this.gamedatas.gamestate;
    var stateName = gamestate.name;
    if ( this.selectedDie === 0 && stateName != 'advPlaceTile' && stateName != 'castleAdvAction' ) { // Exp. 2: parkAdvAction
      this.showMessage( _("You must select a die first"), "error" );
      return;
    }
    var tileClickedId = +this.getPart( evt.currentTarget.id, 2 );
    var oldSelectedTile = this.selectedTile;
    this.cancelSelectedTileToPlace();
    if ( tileClickedId === oldSelectedTile ) {
      return; // We only deselect selected tile (done in cancelSelectedTileToPlace())
    }
    this.selectedTile = tileClickedId;
    dojo.addClass( 'tile_'+this.selectedTile, 'cob_selected' );
    // If we're in an advantage state, this.selectedDie is 0 (checked at the beginning of
    // onChooseTileToPlace()) and possibleMoves should have the list of possible moves at index 0.
    if ( typeof gamestate.args.possibleMoves[this.selectedDie] != 'undefined' ) { // Should not happen if die was successfully selected, but just in case
      let possibleSpaces = gamestate.args.possibleMoves[this.selectedDie].placeTile[this.selectedTile];
      for ( let spaceId in possibleSpaces ) {
        dojo.addClass( 'space_'+this.player_id+'_estate_'+spaceId, 'cob_possible' );
        if ( this.selectedDie !== 0 ) { // No need to display check marks in an advantage state
          let wkNeeded = possibleSpaces[spaceId];
          this.placePossMoveItems( wkNeeded, 'possMove_wrap_space_'+spaceId );
        }
      }
    }
  },

  onAddTileToEstate: function( evt ) {
    // A space in our estate was clicked
    dojo.stopEvent( evt );
    var space = evt.currentTarget.parentElement;
    var gamestate = this.gamedatas.gamestate;
    var stateName = gamestate.name;
    if ( this.checkAction('chooseStartingCastle', true) ){
      if (dojo.hasClass( space, 'cob_possible' )){
        dojo.query( '.cob_space.cob_selected', 'estSpaces_'+this.player_id ).replaceClass( 'cob_possible', 'cob_selected' );
        dojo.replaceClass( space, 'cob_selected', 'cob_possible' );
      }
      else if (dojo.hasClass( space, 'cob_selected' )){
        dojo.replaceClass( space, 'cob_possible', 'cob_selected' );
      }
      return;
    }

    if ( ! this.checkAction('placeTile') ) { return; }
    // We could just check if clicked space has class cob_possible, but it could be really
    // confusing in case of a bug preventing valid spaces to have cob_possible class.
    if ( this.selectedTile === null ) {
      this.showMessage( _("You must select a tile first"), "error" );
      return;
    }
    if ( this.selectedDie === 0 && stateName != 'advPlaceTile' && stateName != 'castleAdvAction' ) {
      this.showMessage( _("You must select a die first"), "error" );
      return;
    }
    var spaceId = this.getPart( evt.currentTarget.id, 3 );
    if ( typeof gamestate.args.possibleMoves[this.selectedDie].placeTile[this.selectedTile] == 'undefined' ||
          ! (spaceId in gamestate.args.possibleMoves[this.selectedDie].placeTile[this.selectedTile] ) ) {
      this.showMessage( _("You can't place this tile here"), "error" );
      return;
    }
    this.ajaxAction( "placeTile", { 
                                    dieChosen: this.selectedDie,
                                    tileId: this.selectedTile,
                                    spaceId: spaceId } );
  },

  onSellGoods: function( evt ) {
    dojo.stopEvent( evt );
    if ( ! this.checkAction('sellGoods') ) { return; }
    var stateName = this.gamedatas.gamestate.name;
    if ( this.selectedDie === 0 && stateName != 'advSellGoods' && stateName != 'castleAdvAction' ) { // Exp. 2: parkAdvAction
      this.showMessage( _("You must select a die first"), "error" );
      return;
    }
    var goodsId = this.getPart( evt.currentTarget.id, 1 );
    this.ajaxAction( "sellGoods", { dieChosen: this.selectedDie, goodsId: goodsId } );
  },

  onTakeWorkers: function( evt ) {
    dojo.stopEvent( evt );
    if ( ! this.checkAction('takeWorkers') ) { return; }
    var stateName = this.gamedatas.gamestate.name;
    if ( this.selectedDie === 0 && stateName != 'castleAdvAction' ) { // Exp. 2: parkAdvAction
      this.showMessage( _("You must select a die first"), "error" );
      return;
    }
    this.ajaxAction( "takeWorkers", { dieChosen: this.selectedDie } );
  },

  onClickDepot: function( evt ) {
    dojo.stopEvent( evt );
    if ( ! this.checkAction('chooseDepot') ) { return; } // Should not happen since depot clickzone was displayed, but anyway
    var depotClicked = this.getPart( evt.currentTarget.id, 3 );
    if ( this.gamedatas.gamestate.name == 'client_choose2ndDepot' ) {
      this.ajaxAction( "chooseDepot", { depot1: this.clientStateArgs.depot1, depot2: depotClicked } );
    }
    else if ( this.gamedatas.gamestate.args.hasKnowledge5 ) {
      this.clientStateArgs.depot1 = +depotClicked;
      this.setClientState( 'client_choose2ndDepot', {
                descriptionmyturn: _("You can select a second depot, or "),
                possibleactions: [ 'chooseDepot', 'undoTurn' ],
      } );
    }
    else {
      // No knowledge 5 tile, standard choose depot action
      this.ajaxAction( "chooseDepot", { depot1: depotClicked, depot2: -1 } );
    }
  },

  onNo2ndDepot: function( evt ) {
    dojo.stopEvent( evt );
    if ( ! this.checkAction('chooseDepot') ) { return; }
    this.ajaxAction( "chooseDepot", { depot1: this.clientStateArgs.depot1, depot2: -1 } );
  },

  onChooseDepot: function( evt ) {
    dojo.stopEvent( evt );
    if ( ! this.checkAction('chooseDepot') ) { return; }
    var divSplit = evt.currentTarget.id.split('_');
    var depot1 = divSplit[2];
    // if knowledge tile 5 is in this player's estate, they can choose 2 adjacent depots
    var depot2 = (divSplit.length == 4) ? divSplit[3] : -1;
    this.ajaxAction( "chooseDepot", { depot1: depot1, depot2: depot2 } );
  },

  onSelectGoods: function( evt ) {
    dojo.stopEvent( evt );
    dojo.toggleClass( evt.currentTarget, 'cob_selected' );
  },

  onValidateGoodsChoice: function( evt ) {
    dojo.stopEvent( evt );
    // We scan goods icons to see which ones are selected. Their type are stored in an array
    var goods=[];
    dojo.query('.goods_choice', 'pagemaintitletext').forEach(dojo.hitch(this, function (node) {
      if ( dojo.hasClass(node, 'cob_selected') ) {
        goods.push( this.getPart( node.id, 2 ) );
      }
    }));
    if ( goods.length !== this.nbToSelect ) {
      this.showMessage( _("Wrong number of goods type selected"), "error" );
      return;
    }
    this.ajaxAction( "chooseGoods", { goods: goods.join() } );
  },

  onEndAction: function( evt ) {
    dojo.stopEvent( evt );
    if ( ! this.checkAction('endAction') ) { return; }
    this.ajaxAction( "endAction", {} );
  },

  onUndoTurn: function( evt ) {
    dojo.stopEvent( evt );
    if ( ! this.checkAction('undoTurn') ) { return; }
    this.ajaxAction( "undoTurn", {} );
  },

  onConfirmTurn: function( evt ) {
    dojo.stopEvent( evt );
    if ( ! this.checkAction('turnConfirmed') ) { return; }
    this.ajaxAction( "turnConfirmed", {} );
  },

  ///////////////////////////////////////////////////
  //// Reaction to cometD notifications

  /*
      setupNotifications:
      In this method, you associate each of your game notifications with your local method to handle it.
      Note: game notification names correspond to "notifyAllPlayers" and "notifyPlayer" calls in
            your castlesofburgundy.game.php file.
  */
  setupNotifications: function() {

    // here, associate your game notifications with local methods
    dojo.subscribe( 'availableBoards', this, "notif_availableBoards" );
    dojo.subscribe( 'playerEstate', this, "notif_playerEstate" );
    dojo.subscribe( 'startingCastleplaced', this, "notif_startingCastleplaced" );
    dojo.subscribe( 'startingBoardsAndCastles', this, "notif_startingBoardsAndCastles" );
    dojo.subscribe( 'undoSetupChoices', this, "notif_undoSetupChoices" );
    dojo.subscribe( 'newPhase', this, "notif_newPhase" );
    this.notifqueue.setSynchronous( 'newPhase', 1000 );
    dojo.subscribe( 'newRound', this, "notif_newRound" );
    dojo.subscribe( 'turnPlayed', this, "notif_turnPlayed" );
    dojo.subscribe( 'tileDiscarded', this, "notif_tileDiscarded" );
    dojo.subscribe( 'tileTakenToStorage', this, "notif_tileTakenToStorage" );
    this.notifqueue.setSynchronous( 'tileTakenToStorage', 1000 );
    dojo.subscribe( 'tileAddedToEstate', this, "notif_tileAddedToEstate" );
    this.notifqueue.setSynchronous( 'tileAddedToEstate', 1000 );
    dojo.subscribe( 'goodsTaken', this, "notif_goodsTaken" );
    this.notifqueue.setSynchronous( 'goodsTaken', 1000 );
    dojo.subscribe( 'noGoodsTaken', this, "notif_noGoodsTaken" );
    dojo.subscribe( 'goodsSold', this, "notif_goodsSold" );
    this.notifqueue.setSynchronous( 'goodsSold', 1000 );
    dojo.subscribe( 'workersTaken', this, "notif_workersTaken" );
    this.notifqueue.setSynchronous( 'workersTaken', 300 );
    dojo.subscribe( 'advantage', this, "notif_advantage" );
    dojo.subscribe( 'advantageRefused', this, "notif_advantageRefused" );
    dojo.subscribe( 'undoTurn', this, "notif_undoTurn" );
    dojo.subscribe( 'endOfPhase', this, "notif_endOfPhase" );
    dojo.subscribe( 'tileScoring', this, "notif_tileScoring" );
    this.notifqueue.setSynchronous( 'tileScoring', 300 );
    dojo.subscribe( 'remScoring', this, "notif_remScoring" );
    dojo.subscribe( 'finalScoring', this, "notif_finalScoring" );

    // For all these notif types, when they're sent to all players when a turn is confirmed, we
    // want to prevent the interface from displaying a message in the active player game log
    // because a message for this action has already been displayed during their turn.
    ['tileDiscarded','tileTakenToStorage','tileAddedToEstate','watchtowerPoints','goodsTaken','noGoodsTaken',
    'goodsSold','workersTaken','advantage','advantageRefused','pointsForAnimals','regionCompleted','bonusTile'].
        forEach( function(notifType){
          this.notifqueue.setIgnoreNotificationCheck( notifType, 
                                                      (notif) => ( notif.args.plToIgnore && (notif.args.plToIgnore == this.player_id) ) );
        }, this );
  },

  // from this point and below, you can write your game notifications handling methods

  notif_availableBoards: function( notif ) {
    this.gamedatas.players[this.player_id].board_choice_1 = notif.args.avBoards[0].boardNb;
    this.gamedatas.players[this.player_id].board_choice_2 = notif.args.avBoards[1].boardNb;
    this.gamedatas.players[this.player_id].bc1_estSp = notif.args.avBoards[0].estSp;
    this.gamedatas.players[this.player_id].bc2_estSp = notif.args.avBoards[1].estSp;
  },

  notif_playerEstate: function( notif ) {
    // This notif is ONLY RECEIVED FOR OUR OWN ESTATE! when we need to place a castle before 1st phase
    this.placeEstSpBg( notif.args.plId, notif.args.plEstSpaces );
    var zoom = this.playAreaZoom;
    dojo.query( '.estSpaceBg, .tile_real' ).style( {
                                    width: (this.tileWidth*zoom) + 'px',
                                    height: (this.tileHeight*zoom) + 'px',
    } );
    this.boardChosen = true;
    var bdNbDivId = 'plBdNumber_'+this.player_id;
    $(bdNbDivId).innerHTML = notif.args.board_nb;
    dojo.style( bdNbDivId, 'fontSize', this.plBoardNumberFontSize*zoom + 'px' );
    dojo.replaceClass( 'button_chooseCastleConfirm', 'bgabutton_blue', 'bgabutton_gray' );
    dojo.style( 'availableBoards', 'display', 'none' );
    this.gamedatas.gamestate.descriptionmyturn = this.gamedatas.gamestate.descriptionmyturnCastle;
    this.updatePageTitle();
  },
  
  notif_startingCastleplaced: function( notif ) {
    dojo.query( '.cob_space', 'estSpaces_'+this.player_id ).removeClass( 'cob_selected cob_possible' );
    this.placeTile( notif.args.castle );
    var zoom = this.playAreaZoom;
    dojo.style( 'tile_'+notif.args.castle.id, { width: (this.tileWidth*zoom) + 'px', height: (this.tileHeight*zoom) + 'px'} );
  },

  notif_startingBoardsAndCastles: function( notif ) {
    var zoom = this.playAreaZoom;
    if ( notif.args.beginnerSetup ) {
      this.boardChosen = true; // Should be useless now, but just to be consistent with other setup
                              // option in case of weird variants or something.
    }
    // In case of a beginner setup, player estates and starting castles are placed now for
    // everybody (no setup state), else they're placed for everyone BUT current player (it's
    // already placed for them).
    for ( var plId in notif.args.allPlEstSpaces ) {
      if ( notif.args.beginnerSetup || plId != this.player_id ) {
        this.placeEstSpBg( plId, notif.args.allPlEstSpaces[plId] );
      }
    }
    for ( var plId in notif.args.boardNbs ) {
      $('plBdNumber_'+plId).innerHTML = notif.args.boardNbs[plId];
    }
    dojo.query( '.plBdNumber' ).style( 'fontSize', this.plBoardNumberFontSize*zoom + 'px' );
    for ( var i in notif.args.castles ) {
      var castle = notif.args.castles[i];
      if ( notif.args.beginnerSetup || castle.player_id != this.player_id ) {
        this.placeTile( castle );
      }
    }
    dojo.query( '.estSpaceBg, .tile_real' ).style( {
                                    width: (this.tileWidth*zoom) + 'px',
                                    height: (this.tileHeight*zoom) + 'px',
    } );
    // Should we destroy availableBoards div?
    if ( $('availableBoards') ) {
      dojo.destroy( 'availableBoards' );
    }
  },

  notif_undoSetupChoices: function( notif ){
    if ( notif.args.castleId ) {
      dojo.destroy( 'tile_'+notif.args.castleId );
    }
    if ( this.gamedatas.setupOption == 1 ) {
      this.boardChosen = false;
      dojo.empty( 'plBdNumber_'+this.player_id );
      dojo.empty( 'estBg_'+this.player_id );
      dojo.query( '.cob_space', 'estSpaces_'+this.player_id ).removeClass( 'cob_selected cob_possible' );
      // confirm button color? needed if updatePageTitle() does not execute onUpdateActionButtons()
      dojo.style( 'availableBoards', 'display', 'block' );
      this.gamedatas.gamestate.descriptionmyturn = this.gamedatas.gamestate.descriptionmyturnBoard;
      this.updatePageTitle();
    }
    else {
      for ( var i in notif.args.possibleSpaces ) {
        let spaceId = notif.args.possibleSpaces[i];
        dojo.addClass( 'space_'+this.player_id+'_estate_'+spaceId, 'cob_possible' );
      }
    }
  },

  notif_newPhase: function( notif ) {
    this.phaseNb = notif.args.phaseNb;
    dojo.query( '.tile', 'main_board' ).forEach( function(tileNode) {
      this.slideToDomNode( tileNode, 'discarded_phase'+(this.phaseNb-1) );
    }, this );
    // Change phase indicator
    dojo.query( '.cob_phase', 'phase_ctnr' ).removeClass( 'currentPhase' );
    dojo.addClass( 'phase'+notif.args.phaseLetter, 'currentPhase' );
    dojo.style( 'whiteDie', 'visibility', 'visible' ); // Was hidden before 1st roll, during game setup
    // Add new tiles for this phase on main board
    for ( var i in notif.args.drawnTiles ) {
      this.placeTile( notif.args.drawnTiles[i] );
    }
    // New goods
    for ( var i in notif.args.drawnGoods ) {
      this.placeGoods( notif.args.drawnGoods[i] );
    }
    var zoom = this.playAreaZoom;
    dojo.query( '.goods', 'goods_round_ctnr' ).style( {
                                    width: (this.goodsSize*zoom) + 'px',
                                    height: (this.goodsSize*zoom) + 'px',
    } );
    dojo.query( '.tile_real', 'main_board' ).style( {
                                    width: (this.tileWidth*zoom) + 'px',
                                    height: (this.tileHeight*zoom) + 'px',
    } );
  },

  notif_newRound: function( notif ) {
    var whiteDie = notif.args.depot;
    dojo.query( '.cob_turn_played', 'ship_order_ctnr' ).removeClass( 'visible' ); // No {display: none;}, we
                            // shrink it instead, because it helps to vertically align player name
    for ( var i in notif.args.dice ) {
      var die = notif.args.dice[i];
      var dieDivId = 'die_'+die.plId+'_'+die.dieNb;
      dojo.replaceClass( dieDivId, 'cob_available', 'cob_used' );
      this.setDieBgPos( dieDivId, die.dieValue,
                      this.gamedatas.players[die.plId].color );
    }
    this.goodsMainDepots[whiteDie][notif.args.zoneNb].placeInZone( "goods_"+notif.args.goodsId );
    this.setDieBgPos( 'whiteDie', whiteDie, 'ffffff' );
  },

  //notif_newTurn: function( notif ) {
  //},

  notif_turnPlayed: function( notif ) {
    dojo.addClass( 'turn_played_'+notif.args.plId, 'visible' );
  },

  notif_tileDiscarded: function( notif ) {
    var tileDivId = 'tile_'+notif.args.tileId;
    if ( notif.args.plId == this.player_id ) {
      dojo.removeClass( tileDivId, 'cob_selected' );
    }
    // Since we reset clientStateArgs in notif_tileTakenToStorage (because clientStateArgs.tileClickedId
    // is set when not discarding a tile), we don't need to reset it here.
    this.slideToDomNode( tileDivId, 'discarded_tiles', 800 );
  },

  notif_tileTakenToStorage: function( notif ) {
    var tileId = notif.args.tileId;
    var plId = notif.args.plId;
    var gamestate = this.gamedatas.gamestate;
    if ( plId == this.player_id ) {
      if ( ! ( notif.args.bTileBought && (gamestate.name=='advPlaceTile'||gamestate.name=='castleAdvAction') ) ) {
        // We don't want to remove cob_possible class (done in cancelDieSelectedEffects) from various game elements when buying a tile during an advantage state
        this.cancelDieSelectedEffects();
      }
      this.cancelSelectedTileToPlace();
      this.resetClientStateArgs();
      if ( gamestate.name == 'client_chooseSilvOrWorkers' ) {
        this.restoreServerGameState();
      }
    }
    if ( notif.args.bTileBought ) {
      if ( notif.args.nbSilverlings !== null ) {
        this.updateSilverlings( plId, notif.args.nbSilverlings );
      }
      if ( notif.args.nbWorkers !== null ) {
        this.updateWorkers( plId, notif.args.nbWorkers );
      }
      if ( plId == this.player_id ) {
        this.tileBoughtThisTurn = "1";
        dojo.query( '.tile', 'mb_spaces_depots_ctnr' ).removeClass( 'cob_possible' );
        // If this tile was bought during an advantage state, we didn't change state so
        // descriptionmyturn was not updated in onEnteringState, and we must update it here.
        if ( gamestate.name == 'advPlaceTile'
            || gamestate.name == 'castleAdvAction' ) {
          this.gamedatas.gamestate.descriptionmyturn = gamestate.descriptionmyturnDefault;
          this.updatePageTitle();
          // Update possibleMoves according to new tile bought
          this.gamedatas.gamestate.args.possibleMoves[0].placeTile[tileId] = notif.args.updPossMovesNewTile;
          if ( Object.keys(notif.args.updPossMovesNewTile).length > 0 ) {
            dojo.addClass( 'tile_'+tileId, 'cob_possible' );
            // Should we also add a green check mark?
          }
        }
      }
    }
    else {
      if ( notif.args.dieNb !== '0' ) {
        // A die was used (no advantage from castle or building)
        this.dieUsed( plId, notif.args.dieNb );
      }
      if ( typeof notif.args.newNbWorkers !== 'undefined' ) {
        this.updateWorkers( plId, notif.args.newNbWorkers );
      }
    }
    this.slideToDomNode('tile_'+tileId,
                        'space_'+plId+'_storage_'+notif.args.storageSpace,
                        800);
  },

  notif_tileAddedToEstate: function( notif ) {
    var plId = notif.args.plId;
    var tileId = notif.args.tileId;
    if ( plId == this.player_id ) {
      this.cancelSelectedTileToPlace();
      this.cancelDieSelectedEffects();
      if ( tileId == 61 ) {
        this.hasKnowledge6 = true;
      }
    }
    // dieNb is null if this tile was placed with a castle or city hall advantage
    // and not with a die, in which case we have nothing to update on dice
    if ( notif.args.dieNb == 1 || notif.args.dieNb == 2 ) {
      // A die was used (no advantage from castle or building)
      this.dieUsed( plId, notif.args.dieNb );
    }
    this.slideToDomNode('tile_'+tileId,
                        'space_'+plId+'_estate_'+notif.args.spaceId,
                        800);
    if ( typeof notif.args.newNbWorkers !== 'undefined' ) {
      this.updateWorkers( plId, notif.args.newNbWorkers );
    }
    if ( typeof notif.args.nbSilverlings !== 'undefined' ) {
      this.updateSilverlings( plId, notif.args.nbSilverlings );
    }
    if ( typeof notif.args.score !== 'undefined' ) {
      this.bga.playerPanels.getScoreCounter(plId).toValue( notif.args.score );
    }
    // Move this in a notif_bonusTile? (only a log message at the moment, don't know why this slide
    // is here and not in a notif_bonusTile) <= Maybe because it's better if the slide of the bonus
    // tile is just after the slide of the tile, and not after other game animations?
    if ( typeof notif.args.bonusTile !== 'undefined' ) {
      this.slideToDomNode( 'bonTile_'+notif.args.bonusTile, 'player_board_'+plId );
    }
    if ( typeof notif.args.turnOrderUpdate !== 'undefined' ) {
      var upd = notif.args.turnOrderUpdate;
      this.orderTrackZones[upd.oldPos].
                      removeFromZone( 'ordertrack_disc_'+plId, false, null );
      this.orderTrackZones[upd.newPos].placeInZone( 'ordertrack_disc_'+plId, upd.newLevel );
      dojo.style( 'ordertrack_disc_'+plId, 'zIndex', upd.newLevel ); //temp <- why temp?
      // update Zone item weight for discs (if any) that were above updated disc
      for ( var i in this.orderTrackZones[upd.oldPos].items ) {
        var item = this.orderTrackZones[upd.oldPos].items[i];
        if ( item.weight > upd.oldLevel ) {
          dojo.style( item.id, 'zIndex', item.weight-1 ); //temp <- why temp?
          this.orderTrackZones[upd.oldPos].items[i].weight--;
        }
      }
      // 2nd exp: if upd.seqOrd, increment weight (only if = newPos, if not checked by server)
      // Move this player's name in turn order list
      dojo.place( 'pl_ship_order_'+plId, 'ship_order_ctnr', notif.args.newTurnOrder - 1 );
    }
  },

  notif_goodsTaken: function( notif ) {
    var plId = notif.args.plId;
    for ( var i in notif.args.goodsTilesToMove ) {
      var tile = notif.args.goodsTilesToMove[i];
      this.goodsMainDepots[tile.depot][tile.zoneNb].removeFromZone( 'goods_'+tile.id, false, null );
      this.goodsPlStorage[plId][tile.stSpace].placeInZone( 'goods_'+tile.id );
      if ( plId == this.player_id ) {
        this.connect( $('goods_'+tile.id), 'onclick', 'onSellGoods' );
      }
    }
    if ( plId == this.player_id && this.gamedatas.gamestate.name == "chooseGoods" ) {
      this.nbToSelect = null;
      dojo.query( '.goods_choice', 'pagemaintitletext' ).forEach(dojo.destroy);
    }
  },

  notif_noGoodsTaken: function( notif ) {
  },

  notif_goodsSold: function( notif ) {
    var plId = notif.args.plId;
    if ( plId == this.player_id ) {
      this.cancelSelectedTileToPlace();
      this.cancelDieSelectedEffects();
    }
    if ( notif.args.dieNb !== '0' ) {
      this.dieUsed( plId, notif.args.dieNb );
    }
    if ( typeof notif.args.newNbWorkers !== 'undefined' ) {
      this.updateWorkers( plId, notif.args.newNbWorkers );
    }
    this.updateSilverlings( plId, notif.args.silverlings );
    this.updateSoldGoods( plId, notif.args.nbAllSoldGoodsPerType );
    this.bga.playerPanels.getScoreCounter(plId).toValue( notif.args.score );
    // slide goods tile(s)
    var zone = this.goodsPlStorage[plId][notif.args.storageZoneNb];
    for ( var i in notif.args.soldGoods ) {
      var goodsDivId = 'goods_'+notif.args.soldGoods[i];
      this.attachToNewParent( goodsDivId, 'goods_sold_'+plId );
      zone.removeFromZone( goodsDivId, false, 'goods_sold_'+plId );
    }
  },

  notif_workersTaken: function( notif ) {
    var plId = notif.args.plId;
    if ( notif.args.dieNb !== '0' ) {
      this.dieUsed( plId, notif.args.dieNb ); // Change css classes for this die
    }
    this.updateWorkers( plId, notif.args.nbWorkers );
    if ( typeof notif.args.nbSilverlings !== 'undefined' ) {
      this.updateSilverlings( plId, notif.args.nbSilverlings );
    }
  },

  notif_advantage: function( notif ) {
  },

  notif_advantageRefused: function( notif ) {
  },

  notif_undoTurn: function( notif ) {
    //var plId = this.player_id;
    var plId = notif.args.plId;
    var playerBoardDiv = 'cob_player_board_'+plId;
    var shipPosition = notif.args.shipPosition;
    var shipLevel = notif.args.shipLevel;
    if ( plId == this.player_id ) {
      this.tileBoughtThisTurn = "0";
      this.nbToSelect = null;
      this.resetClientStateArgs();
      this.cancelSelectedTileToPlace();
      this.cancelDieSelectedEffects();
    }
    dojo.query( '.cob_die', playerBoardDiv ).replaceClass( 'cob_available', 'cob_used cob_selected' );
    // Reset score, workers, silverlings, number of sold goods, ship position, ...
    this.bga.playerPanels.getScoreCounter(plId).setValue( notif.args.plScore );
    this.updateWorkers( plId, notif.args.nbWorkers );
    this.updateSilverlings( plId, notif.args.nbSilverlings );
    this.updateSoldGoods( plId, notif.args.nbSoldGoods );

    for (var logId in this.log_to_move_id) {
      var moveId = +this.log_to_move_id[logId];
      if ( notif.args.movesToCancel.indexOf(moveId) != -1 ) {
        dojo.addClass('log_' + logId, 'cob_cancel');
      }
    }

    // Only if ship position changed?
    dojo.place( 'pl_ship_order_'+plId, 'ship_order_ctnr', 'last' );//place it temporarily in the last position so that the div isn't taken into account when counting ship_order_ctnr's children in the following dojo.place 
    dojo.place( 'pl_ship_order_'+plId, 'ship_order_ctnr', notif.args.newTurnOrder - 1 );
    for ( var i in this.orderTrackZones[shipPosition].items ) {
      var item = this.orderTrackZones[shipPosition].items[i];
      if ( item.weight >= shipLevel ) {
        dojo.style( item.id, 'zIndex', item.weight+1 ); //temp <- why temp?
        item.weight++;
      }
    }
    this.orderTrackZones[notif.args.oldShipPosition].
                    removeFromZone( 'ordertrack_disc_'+plId, false, null );
    this.orderTrackZones[shipPosition].placeInZone( 'ordertrack_disc_'+plId, shipLevel );
    dojo.style( 'ordertrack_disc_'+plId, 'zIndex', shipLevel ); //temp <- why temp?
    // 2nd expansion: decrement weight of disc that was above moved disc

    // Move back to their original place pieces that have moved
    for ( var i in notif.args.piecesToMove ) {
      var pieceToMove = notif.args.piecesToMove[i];
      switch( pieceToMove.type ) {
        case 'tile':
          var pieceDivId = 'tile_'+ pieceToMove.piece.id;
          var destDivId = this.getTileDestDivId( pieceToMove.piece );
          this.slideToDomNode( pieceDivId, destDivId, 800 );
          if ( plId == this.player_id && pieceToMove.piece.id == 61 && pieceToMove.piece.location != 'estate' ) { // Should never be estate with current rules, but it's safer to add this in case of a future expansion making it possible to remove a tile from estate.
            this.hasKnowledge6 = false;
          }
          break;
        case 'bonusTile':
          this.slideToDomNode( 'bonTile_'+pieceToMove.piece.id, 'bonus_tiles_ctnr' );
          break;
        case 'goods':
          var pieceDivId = 'goods_'+ pieceToMove.piece.id;
          var goodsDest = this.getGoodsDivAndZone( pieceToMove.piece );
          var goodsOrig = this.getGoodsDivAndZone( pieceToMove.orig );
          if ( goodsOrig.zone !== null ) {
            goodsOrig.zone.removeFromZone( pieceDivId, false, null );
          }
          goodsDest.zone.placeInZone( pieceDivId );
          if ( plId == this.player_id ) {
            // Since placeInZone() uses attachToNewParent(), which destroys connections,
            // we need to connect goods again to onSellGoods if they go to storage
            // Are we SURE that placeInZone() will always destroy connections? Should
            // we always disconnect before connecting, just in case? (to avoid double connections)
            if ( pieceToMove.piece.location == 'storage' ) {
              this.connect( $(pieceDivId), 'onclick', 'onSellGoods' );
            }
            else {
              this.disconnect( $(pieceDivId), 'onclick' );
            }
          }
          break;
      }
    }
  },

  notif_endOfPhase: function( notif ) {
    for ( var plId in notif.args.nbSilverlings ) {
      this.updateSilverlings( plId, notif.args.nbSilverlings[plId] );
    }
    for ( var plId in notif.args.nbWorkers ) {
      this.updateWorkers( plId, notif.args.nbWorkers[plId] );
    }
  },

  notif_tileScoring: function( notif ) {
    var args = notif.args;
    this.bga.playerPanels.getScoreCounter(args.plId).incValue( args.plScore );
  },

  notif_remScoring: function( notif ) {
    var args = notif.args;
    var points = +args.unsGdsScore + (+args.sScore) + (+args.wScore);
    this.bga.playerPanels.getScoreCounter(args.plId).incValue( points );
  },

  notif_finalScoring: function( notif ) {
    this.buildFinalScoringTable( notif.args.scoreTable );
  },

});
});
